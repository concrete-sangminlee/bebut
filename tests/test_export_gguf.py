"""GGUF 내보내기 검증 — gguf 리더로 구조를, llama.cpp로 실제 추론·토큰화를 확인한다.

둘 다 저장소 의존성이 아니므로 없으면 해당 테스트만 건너뛴다.
설치: pip install gguf llama-cpp-python \\
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

llama.cpp 비교는 KV 캐시를 F32로 둔다(type_k/type_v=0). 기본값 F16 캐시는 그 자체로
logits를 ~5e-3(상대) 흔들어서, 내보내기 오류와 캐시 반올림을 구분할 수 없다.
"""

import functools
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

import export_gguf
import export_hf
from chat import render
from model import GPT, ModelConfig
from tests.conftest import ROOT

gguf = pytest.importorskip("gguf")

CFG = ModelConfig(vocab_size=65536, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=128)
PROMPTS = ["대한민국의 수도는 서울입니다. The quick brown fox 123", "안녕하세요 저는 학생입니다",
           "def f(x): return x ** 2"]


def _random_gpt(cfg: ModelConfig, seed: int = 0) -> GPT:
    """초기화 그대로(std 0.02)면 logits가 거의 균일해 순열 실수도 통과할 수 있다.
    가중치를 크게 흔들어 차원 배치가 틀리면 확실히 드러나게 한다 (test_export_hf.py와 같은 방식)."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1.0 if "emb" in name else 0.3)
            else:
                p.uniform_(0.5, 1.5)
    return model.eval()


def _full_logits(model: GPT, ids: list[int]) -> np.ndarray:
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]), targets=torch.tensor([ids]))
    return logits[0].numpy()


@pytest.fixture(scope="module")
def model():
    return _random_gpt(CFG)


@pytest.fixture(scope="module")
def exported(tmp_path_factory, model, real_tok):
    """타입별 GGUF (실제 64K vocab 토크나이저 포함)."""
    d = tmp_path_factory.mktemp("gguf")
    paths = {}
    for q in export_gguf.QTYPES:
        paths[q] = str(d / f"m_{q}.gguf")
        export_gguf.export_gguf(model.state_dict(), CFG, real_tok, paths[q], q, chat=True,
                                name="bebut-test", write_modelfile=(q == "q8_0"))
    return paths


@functools.lru_cache(maxsize=None)
def _reader(path):
    """GGUFReader는 6만 개짜리 vocab 배열을 읽느라 파일 하나에 2초 가까이 걸린다 — 모듈 안에서 한 번만."""
    return gguf.GGUFReader(path)


def _field(reader, key):
    return reader.fields[key].contents()


def _expected_tensors(model) -> dict[str, torch.Tensor]:
    hf = export_hf.convert_state_dict(model.state_dict(), CFG)
    return {export_gguf.gguf_name(k): v for k, v in hf.items()}


# ---------------- 구조 (gguf 리더) ----------------


def test_metadata(exported, real_tok):
    r = _reader(exported["f32"])
    sp = real_tok.special_tokens
    expect = {
        "general.architecture": "qwen3", "general.name": "bebut-test", "general.file_type": 0,
        "general.alignment": 32,
        "qwen3.context_length": 128, "qwen3.embedding_length": 64, "qwen3.block_count": 2,
        "qwen3.feed_forward_length": CFG.ffn_dim, "qwen3.attention.head_count": 4,
        "qwen3.attention.head_count_kv": 2, "qwen3.attention.key_length": 16,
        "qwen3.attention.value_length": 16,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "llama-bpe",
        "tokenizer.ggml.bos_token_id": sp["<|bos|>"], "tokenizer.ggml.eos_token_id": sp["<|im_end|>"],
        "tokenizer.ggml.eot_token_id": sp["<|im_end|>"], "tokenizer.ggml.padding_token_id": sp["<|pad|>"],
        "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_eos_token": False,
        "tokenizer.chat_template": export_hf.CHAT_TEMPLATE,
    }
    for k, v in expect.items():
        assert _field(r, k) == v, k
    assert _field(r, "qwen3.rope.freq_base") == pytest.approx(CFG.rope_theta)
    assert _field(r, "qwen3.attention.layer_norm_rms_epsilon") == pytest.approx(CFG.norm_eps)
    # 권장 샘플링 — 없으면 llama-server는 top_k 40 · min_p 0.05로 생성한다 (sample.py와 다른 분포)
    assert _field(r, "general.sampling.top_k") == 0
    assert [_field(r, f"general.sampling.{k}") for k in ("temp", "top_p", "min_p", "penalty_repeat")] == \
        pytest.approx([0.7, 0.95, 0.0, 1.0])
    file_types = {q: _field(_reader(p), "general.file_type") for q, p in exported.items()}
    assert file_types == {"f32": 0, "f16": 1, "bf16": 32, "q8_0": 7, "q4_0": 2}


def test_vocab_arrays(exported, real_tok):
    r = _reader(exported["f32"])
    tokens, types = _field(r, "tokenizer.ggml.tokens"), _field(r, "tokenizer.ggml.token_type")
    merges = _field(r, "tokenizer.ggml.merges")
    b2u = export_hf.bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}
    assert len(tokens) == len(types) == real_tok.vocab_size == CFG.vocab_size
    for i in range(256 + len(real_tok.merges)):  # 문자열을 바이트로 되돌리면 bebut vocab과 같다
        assert bytes(u2b[c] for c in tokens[i]) == real_tok.vocab[i]
    for text, i in real_tok.special_tokens.items():
        assert tokens[i] == text and types[i] == export_gguf.TOKEN_CONTROL
    assert set(types[:256 + len(real_tok.merges)]) == {export_gguf.TOKEN_NORMAL}
    assert len(merges) == len(real_tok.merges)
    a, b = real_tok.merges[1000]
    assert merges[1000] == f"{tokens[a]} {tokens[b]}"


def test_tensor_layout(exported, model):
    r = _reader(exported["f32"])
    expected = _expected_tensors(model)
    names = {t.name for t in r.tensors}
    assert names == set(expected) and "output.weight" not in names  # 임베딩 공유
    for t in r.tensors:
        assert list(t.shape) == list(reversed(expected[t.name].shape)), t.name  # ggml은 역순
        assert t.data_offset % 32 == 0, t.name


@pytest.mark.parametrize("qtype,np_dtype,torch_dtype", [
    ("f32", "<f4", torch.float32), ("f16", "<f2", torch.float16), ("bf16", None, torch.bfloat16)])
def test_float_data_bit_exact(exported, model, qtype, np_dtype, torch_dtype):
    r = _reader(exported[qtype])
    expected = _expected_tensors(model)
    for t in r.tensors:
        src = expected[t.name]
        if src.dim() == 1:  # norm은 항상 F32
            assert t.tensor_type == gguf.GGMLQuantizationType.F32
            assert np.array_equal(np.asarray(t.data).reshape(-1), src.numpy())
            continue
        conv = src.to(torch_dtype)
        want = (conv.view(torch.int16).numpy() if torch_dtype is torch.bfloat16
                else conv.numpy().astype(np_dtype)).tobytes()
        assert np.asarray(t.data).tobytes() == want, t.name


def test_q8_0_matches_reference_quantizer(exported, model):
    """gguf-py에 들어 있는 llama.cpp 참조 구현과 바이트까지 같아야 한다."""
    r = _reader(exported["q8_0"])
    expected = _expected_tensors(model)
    for t in r.tensors:
        src = expected[t.name].float().numpy()
        if src.ndim == 1:
            assert t.tensor_type == gguf.GGMLQuantizationType.F32
            continue
        assert t.tensor_type == gguf.GGMLQuantizationType.Q8_0, t.name
        ref = gguf.quants.quantize(src, gguf.GGMLQuantizationType.Q8_0)
        assert np.asarray(t.data).tobytes() == ref.tobytes(), t.name


def test_q4_0_matches_reference_quantizer(exported, model):
    """Q4_0도 gguf-py의 참조 구현과 바이트까지 같다. 출력층과 공유하는 임베딩만 Q8_0으로 남긴다."""
    r = _reader(exported["q4_0"])
    expected = _expected_tensors(model)
    kinds = set()
    for t in r.tensors:
        src = expected[t.name].float().numpy()
        if src.ndim == 1:
            assert t.tensor_type == gguf.GGMLQuantizationType.F32
            continue
        want = (gguf.GGMLQuantizationType.Q8_0 if t.name == "token_embd.weight"
                else gguf.GGMLQuantizationType.Q4_0)
        assert t.tensor_type == want, t.name
        assert np.asarray(t.data).tobytes() == gguf.quants.quantize(src, want).tobytes(), t.name
        kinds.add(t.tensor_type.name)
    assert kinds == {"Q4_0", "Q8_0"}
    assert os.path.getsize(exported["q4_0"]) < os.path.getsize(exported["q8_0"])


def test_quantization_in_chunks_is_byte_identical(monkeypatch):
    """큰 텐서는 잘라서 양자화한다(중간 배열이 텐서의 예닐곱 배라 통째로 하면 메모리가 모자란다).
    블록끼리 독립이므로 어떻게 자르든 통째로 한 것과 바이트 단위로 같아야 한다."""
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):  # bf16 가중치(공개 모델)도 조각마다 fp32로 바꿔 양자화한다
        t = (torch.randn(40, 96) * 3).to(dtype)
        for gtype, fn in ((export_gguf.GGML_Q8_0, export_gguf.quantize_q8_0),
                          (export_gguf.GGML_Q4_0, export_gguf.quantize_q4_0)):
            whole = fn(t.float().numpy())
            for chunk in (32, 96, 1024, 1 << 22):  # 블록 하나 · 한 행 · 여러 행 · 텐서보다 큰 조각
                monkeypatch.setattr(export_gguf, "QUANT_CHUNK", chunk)
                assert export_gguf._tensor_bytes(t, gtype) == whole, (dtype, gtype, chunk)
    assert export_gguf.QUANT_CHUNK % export_gguf.Q8_BLOCK == 0


def test_q4_0_quantizer_edge_cases():
    rng = np.random.default_rng(1)
    for scale in (1e-3, 1.0, 1e3):
        x = (rng.standard_normal((8, 96)) * scale).astype(np.float32)
        x[0, :32] = 0.0                     # 전부 0인 블록
        x[1, :32] = -np.abs(x[1, :32])      # 전부 음수 (최댓값이 음수 → d가 양수)
        x[2, 5] = np.abs(x[2, :32]).max() * 4  # 한 값이 유난히 큰 블록 (나머지가 0 근처로 뭉개진다)
        raw = export_gguf.quantize_q4_0(x)
        assert raw == gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q4_0).tobytes()
        assert len(raw) == x.size // 32 * 18
        deq = export_gguf.dequantize_q4_0(raw, x.shape)
        assert np.array_equal(deq, gguf.quants.dequantize(
            np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18 * 3), gguf.GGMLQuantizationType.Q4_0))
        d = np.abs(x.reshape(-1, 32)).max(1) / 8
        # 한 칸(d) 이내: 대부분 반 칸, 최댓값 반대쪽 끝(−m 근처)만 7칸까지라 한 칸까지 벌어진다
        assert (np.abs(deq - x).reshape(-1, 32).max(1) <= d * 1.01 + 1e-12).all()
        assert np.all(deq[0, :32] == 0)


def test_q8_0_quantizer_edge_cases():
    rng = np.random.default_rng(0)
    for scale in (1e-3, 1.0, 1e3):
        x = (rng.standard_normal((8, 96)) * scale).astype(np.float32)
        x[0, :32] = 0.0  # 전부 0인 블록 — 0으로 나누면 안 된다
        raw = export_gguf.quantize_q8_0(x)
        assert raw == gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).tobytes()
        deq = export_gguf.dequantize_q8_0(raw, x.shape)
        d = np.abs(x.reshape(-1, 32)).max(1) / 127
        d16 = d.astype(np.float16).astype(np.float32)
        bound = 0.5 * d16 + 127 * np.abs(d16 - d) + 1e-12  # 반 칸 + 스케일의 fp16 반올림
        assert (np.abs(deq - x).reshape(-1, 32).max(1) <= bound * 1.0001).all()
        assert np.all(deq[0, :32] == 0)
    # 0.5 바로 아래(0.49999997)는 roundf로 0 — 예전 floor(|v| + 0.5)는 float32 반올림으로 1을 냈다
    x = np.zeros((1, 32), dtype=np.float32)
    x[0, 0], x[0, 1] = 127.0, np.nextafter(np.float32(0.5), np.float32(0))
    assert export_gguf.quantize_q8_0(x) == gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).tobytes()


def test_q8_0_falls_back_for_unaligned_rows(tmp_path, real_tok):
    """행 길이가 32의 배수가 아니면 Q8_0 블록을 못 만들어 F16으로 둔다."""
    cfg = ModelConfig(vocab_size=65536, dim=48, n_layers=1, n_heads=4, n_kv_heads=2, max_seq_len=32)
    p = str(tmp_path / "odd.gguf")
    export_gguf.export_gguf(_random_gpt(cfg).state_dict(), cfg, real_tok, p, "q8_0",
                            write_modelfile=False)
    types = {t.name: t.tensor_type.name for t in gguf.GGUFReader(p).tensors}
    assert types["blk.0.attn_q.weight"] == "F16"       # 입력 차원 48
    assert types["blk.0.ffn_down.weight"] == "Q8_0"    # 입력 차원 ffn_dim=128
    assert types["blk.0.attn_norm.weight"] == "F32"


def test_small_tokenizer_is_padded_to_model_vocab(tmp_path, tiny_tok):
    cfg = ModelConfig(vocab_size=1024, dim=64, n_layers=1, n_heads=4, n_kv_heads=2, max_seq_len=32)
    p = str(tmp_path / "pad.gguf")
    export_gguf.export_gguf(_random_gpt(cfg).state_dict(), cfg, tiny_tok, p, "f32",
                            write_modelfile=False)
    r = gguf.GGUFReader(p)
    tokens, types = _field(r, "tokenizer.ggml.tokens"), _field(r, "tokenizer.ggml.token_type")
    assert len(tokens) == 1024 and tokens[-1] == "<|unused_1023|>"
    assert types[tiny_tok.vocab_size:] == [export_gguf.TOKEN_UNUSED] * (1024 - tiny_tok.vocab_size)


def test_chat_mode_detection():
    for name in ("sft_1b", "dpo_1b", "ci_tiny_sft", "ci_tiny_dpo", "sft_smoke"):
        assert export_gguf.is_chat_config(name), name
    for name in ("base_1b", "ci_tiny", "mid_125m", "debug_30m", "smoke"):
        assert not export_gguf.is_chat_config(name), name


def test_unknown_tensor_is_rejected():
    with pytest.raises(ValueError):
        export_gguf.gguf_name("model.layers.0.mlp.experts.weight")


# ---------------- Ollama Modelfile ----------------


def _render_ollama(template: str, messages) -> str:
    """Go 템플릿 중 이 Modelfile이 쓰는 부분({{- range .Messages }}…{{ end }})만 흉내 낸다."""
    head, rest = template.split("{{- range .Messages }}")
    body, tail = rest.split("{{ end }}")
    out = head
    for m in messages:
        out += body.replace("{{ .Role }}", m["role"]).replace("{{ .Content }}", m["content"])
    return out + tail


def test_modelfile(exported):
    path = os.path.join(os.path.dirname(exported["q8_0"]), "Modelfile")
    text = open(path, encoding="utf-8").read()
    assert "FROM ./m_q8_0.gguf\n" in text
    assert 'PARAMETER stop "<|im_end|>"' in text and 'PARAMETER stop "<|eos|>"' in text
    assert "PARAMETER num_ctx 128" in text
    # Ollama 기본값(top_k 40, repeat_penalty 1.1)이 아니라 sample.py와 같은 샘플링
    for line in ("temperature 0.7", "top_p 0.95", "top_k 0", "min_p 0", "repeat_penalty 1"):
        assert f"PARAMETER {line}\n" in text, line
    template = text.split('TEMPLATE """')[1].split('"""')[0]
    msgs = [{"role": "system", "content": "너는 비서다."}, {"role": "user", "content": "안녕?"},
            {"role": "assistant", "content": "안녕하세요."}, {"role": "user", "content": "이름은?"}]
    assert _render_ollama(template, msgs) == render(msgs, add_generation_prompt=True)


# ---------------- llama.cpp 실제 추론 ----------------


@pytest.fixture(scope="module")
def llama_cpp():
    return pytest.importorskip("llama_cpp")


def _llama(llama_cpp, path, **kw):
    return llama_cpp.Llama(model_path=path, n_ctx=128, logits_all=True, verbose=False, n_threads=4,
                           type_k=0, type_v=0, **kw)  # 0 = GGML_TYPE_F32 (KV 캐시)


def _llama_logits(llm, ids):
    llm.reset()
    llm.eval(ids)
    return np.array(llm.scores[: len(ids)])


def _llama_greedy(llm, ids, n):
    llm.reset()
    llm.eval(ids)
    out = []
    for _ in range(n):
        nxt = int(np.argmax(llm.scores[llm.n_tokens - 1]))
        out.append(nxt)
        llm.eval([nxt])
    return out


def test_llama_cpp_f32_logits_and_greedy_match(llama_cpp, exported, model, real_tok):
    llm = _llama(llama_cpp, exported["f32"])
    for text in PROMPTS:
        ids = real_tok.encode(text)
        ref = _full_logits(model, ids)
        diff = np.abs(_llama_logits(llm, ids) - ref).max()
        assert diff < 1e-3 * ref.std(), (text, diff, ref.std())
        greedy = model.generate(torch.tensor([ids]), 8, temperature=0.0)[0, len(ids):].tolist()
        assert _llama_greedy(llm, ids, 8) == greedy


def test_llama_cpp_needs_rope_permutation(llama_cpp, tmp_path, model, real_tok, monkeypatch):
    monkeypatch.setattr(export_hf, "rope_permutation", lambda hd: torch.arange(hd))
    p = str(tmp_path / "noperm.gguf")
    export_gguf.export_gguf(model.state_dict(), CFG, real_tok, p, "f32", write_modelfile=False)
    ids = real_tok.encode(PROMPTS[0])
    ref = _full_logits(model, ids)
    assert np.abs(_llama_logits(_llama(llama_cpp, p), ids) - ref).max() > 0.5 * ref.std()


def test_llama_cpp_half_and_q8_0_are_close(llama_cpp, exported, model, real_tok):
    """F16/BF16/Q8_0은 반올림만큼 다르다. Q8_0은 llama.cpp가 활성값도 8비트로 바꿔 곱해서
    가장 크게 다르다 — 이 테스트의 가중치는 일부러 크게 흔든 것이라 실제 모델보다 오차가 크다."""
    tol = {"f16": 0.02, "bf16": 0.15, "q8_0": 0.35}  # max|Δlogit| / std(logit) — q4_0은 아래 따로
    for q, t in tol.items():
        llm = _llama(llama_cpp, exported[q])
        agree, greedy_ok = [], 0
        for text in PROMPTS:
            ids = real_tok.encode(text)
            ref = _full_logits(model, ids)
            lc = _llama_logits(llm, ids)
            assert np.abs(lc - ref).max() < t * ref.std(), (q, text)
            agree.append((lc.argmax(-1) == ref.argmax(-1)).mean())
            g = model.generate(torch.tensor([ids]), 8, temperature=0.0)[0, len(ids):].tolist()
            greedy_ok += _llama_greedy(llm, ids, 8) == g
        assert np.mean(agree) > 0.7, (q, agree)
        assert greedy_ok >= (3 if q == "f16" else 1), (q, greedy_ok)


def test_llama_cpp_q4_0_loads_and_tracks_fp32(llama_cpp, exported, model, real_tok):
    """Q4_0 파일을 llama.cpp가 읽고, logit이 fp32 모델과 강하게 상관한다. 4비트라 오차는 Q8_0보다
    크다 — 이 테스트의 가중치는 일부러 크게 흔든 것이라 실제 모델보다 불리한 조건이다."""
    llm = _llama(llama_cpp, exported["q4_0"])
    corr = []
    for text in PROMPTS:
        ids = real_tok.encode(text)
        ref, lc = _full_logits(model, ids), _llama_logits(llm, ids)
        assert np.isfinite(lc).all()
        corr.append(np.corrcoef(lc.reshape(-1), ref.reshape(-1))[0, 1])
    assert min(corr) > 0.8, corr


def test_llama_cpp_k_quant_export(llama_cpp, tmp_path, real_tok):
    """--type q4_k_m: F16을 거쳐 llama.cpp 양자화기로 만든다. 행 길이가 256의 배수가 아닌 ffn_down은
    llama.cpp가 다른 형식으로 바꾼다(bebut-1.2B의 ffn_dim 5,504도 그렇다)."""
    cfg = ModelConfig(vocab_size=real_tok.vocab_size, dim=256, n_layers=1, n_heads=4, n_kv_heads=2,
                      max_seq_len=128, ffn_dim=704)
    m = _random_gpt(cfg)
    out = tmp_path / "k" / "m.gguf"
    export_gguf.export_gguf(m.state_dict(), cfg, real_tok, str(out), "q4_k_m", chat=True, name="k")
    assert sorted(os.listdir(out.parent)) == ["Modelfile", "m.gguf"]  # 중간 F16 파일은 남지 않는다
    r = gguf.GGUFReader(str(out))
    types = {t.name: t.tensor_type.name for t in r.tensors}
    assert types["blk.0.attn_q.weight"] == "Q4_K", types
    assert not types["blk.0.ffn_down.weight"].endswith("_K"), types
    assert _field(r, "general.sampling.top_k") == 0  # 우리 메타데이터를 양자화기가 그대로 옮긴다
    llm = _llama(llama_cpp, str(out))
    ids = real_tok.encode(PROMPTS[0])
    corr = np.corrcoef(_llama_logits(llm, ids).reshape(-1), _full_logits(m, ids).reshape(-1))[0, 1]
    assert corr > 0.9, corr


def _tokenizer_corpus() -> list[str]:
    texts = [
        "대한민국은 동아시아의 한반도 남부에 있는 나라이다. 수도는 서울특별시이며, 국화는 무궁화이다.",
        "The quick brown fox jumps over the lazy dog. It's I'LL we've they're don't",
        "숫자 1234567 과 3.14159, 1,000,000원, 2026-11-04 1234567890123",
        "이모지 🎉🔥👍🏽 👨‍👩‍👧 漢字 かな カタカナ 中文测试",
        "  공백   과\n\n\n줄바꿈\t\t탭  \r\n 처리  ", "a\n\n b", "x \n\n  y", "   \n", "  12 34  ",
        " 앞 공백", "뒤 공백 ", " ", "\n", "\t\n \n",
        "https://github.com/concrete-sangminlee/bebut?tab=readme#전체-재현-절차",
        "def f(x):\n    return x ** 2  # 주석\n\nprint(f(3))",
        '<html><body class="a">안녕</body></html>',
        "edge \x1c\x1d\x1e\x1f \x85 \xa0   　 ​ ﻿ ­ end",
        "é café 한가 ㄱㄴㄷ ㅏㅑ",
        "!!!???... ---- ==== ****", "'s 's'S 'Ll", "a'b'c", "x\r\ny\rz", "Ⅻ ½ ² ٣ ๓ ①②",
    ]
    rng = random.Random(0)
    pool = list("가나다라 abcXYZ 012 .,!?'\"\n\t\r ") + ["　", "\xa0", "\x85", "é", "ß", "🎉", "漢", "ㅋ"]
    texts += ["".join(rng.choice(pool) for _ in range(rng.randint(1, 60))) for _ in range(300)]
    with open(os.path.join(ROOT, "evals", "heldout_ko.json"), encoding="utf-8") as f:
        texts += [q["q"] for q in json.load(f)]
    return texts


def test_llama_cpp_tokenizer_matches_bebut(llama_cpp, exported, real_tok):
    """pre-tokenizer 'llama-bpe'(Llama 3 정규식)가 bebut의 GPT-4식 분할과 같은지 실제로 확인."""
    llm = llama_cpp.Llama(model_path=exported["f32"], vocab_only=True, verbose=False)
    bad = []
    for text in _tokenizer_corpus():
        ids = llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        if ids != real_tok.encode(text):
            bad.append(text)
        elif llm.detokenize(ids).decode("utf-8") != text:
            bad.append(("detokenize", text))
    assert not bad, bad[:5]


def test_llama_cpp_special_tokens_and_eog(llama_cpp, exported, real_tok):
    llm = llama_cpp.Llama(model_path=exported["f32"], vocab_only=True, verbose=False)
    s = render([{"role": "user", "content": "안녕"}])
    assert llm.tokenize(s.encode(), add_bos=False, special=True) == real_tok.encode(s, allowed_special=True)
    plain = llm.tokenize(s.encode(), add_bos=False, special=False)  # 사용자 입력은 special로 해석 안 함
    assert not set(plain) & set(real_tok.special_tokens.values())
    assert llm.token_eos() == real_tok.special_tokens["<|im_end|>"]
    assert llm.token_bos() == real_tok.special_tokens["<|bos|>"]
    # 대화 모드에서도 <|eos|>가 생성 끝이어야 한다 (다른 추론 경로는 둘 다에서 멈춘다)
    vocab = llama_cpp.llama_model_get_vocab(llm._model.model)
    for t in ("<|im_end|>", "<|eos|>"):
        assert llama_cpp.llama_vocab_is_eog(vocab, real_tok.special_tokens[t]), t


# ---------------- CLI ----------------


def test_cli_from_checkpoint(tmp_path, tiny_tok):
    from configs.ci_tiny import model as cfg

    tiny_tok.save(str(tmp_path / "tok.json"))
    torch.manual_seed(0)
    m = GPT(cfg)
    torch.save({"model": m.state_dict(), "step": 7, "config": "ci_tiny"}, tmp_path / "m.pt")
    out = tmp_path / "out" / "tiny.gguf"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "export_gguf.py"), "--ckpt", str(tmp_path / "m.pt"),
                        "--out", str(out), "--tokenizer", str(tmp_path / "tok.json"), "--type", "q8_0"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": ROOT})
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "out" / "Modelfile").exists()
    reader = gguf.GGUFReader(str(out))
    assert _field(reader, "general.name") == "bebut-ci_tiny"
    assert _field(reader, "tokenizer.ggml.eos_token_id") == tiny_tok.special_tokens["<|eos|>"]  # 베이스
    try:
        import llama_cpp
    except ImportError:
        return
    llm = llama_cpp.Llama(model_path=str(out), n_ctx=64, logits_all=True, verbose=False)
    ids = tiny_tok.encode("안녕하세요")
    llm.eval(ids)
    ref = _full_logits(m.eval(), ids)  # 실제 초기화(std 0.02) 그대로인 모델도 Q8_0으로 맞는다
    lc = np.array(llm.scores[: len(ids)])
    assert np.isfinite(lc).all() and np.abs(lc - ref).max() < 0.05 * ref.std() + 1e-3


# ---------------- 양자화 품질 측정 (evals/quant_quality.py) ----------------


def test_quant_quality_helpers():
    from evals.quant_quality import chunks_of, nll_and_top1, summarize

    assert chunks_of(list(range(10)), 4) == [[0, 1, 2, 3], [4, 5, 6, 7]]  # 모자란 꼬리는 버린다
    assert chunks_of(list(range(10)), 4, limit=1) == [[0, 1, 2, 3]]
    logits = np.zeros((3, 5), dtype=np.float32)
    logits[0, 2] = logits[1, 4] = 10.0  # 위치 0은 2를, 위치 1은 4를 예측
    nll, top1 = nll_and_top1(logits, [0, 2, 3])
    assert top1.tolist() == [2, 4] and nll[0] < 0.01 and nll[1] > 5  # 첫 토큰은 채점하지 않는다
    same = summarize(nll, top1, nll, top1)
    assert same["ppl_change_pct"] == 0 and same["top1_agreement"] == 1.0 and same["tokens"] == 2



def test_quant_quality_ppl_change_ci():
    """묶음 단위 짝지은 부트스트랩: 점추정을 감싸고, 차이가 일정하면 구간이 그 값 하나로 좁혀진다."""
    from evals.quant_quality import ppl_change_ci, summarize

    rng = np.random.default_rng(0)
    ref = rng.gamma(2.0, 1.0, (40, 31)).ravel()
    noisy = ref + rng.normal(0.02, 0.2, ref.size)
    r = summarize(noisy, np.zeros(ref.size), ref, np.zeros(ref.size), n_chunks=40)
    lo, hi = r["ppl_change_pct_ci95"]
    assert lo < r["ppl_change_pct"] < hi and 0 < lo  # 평균 +0.02 nat이면 0을 걸치지 않는다
    lo, hi = ppl_change_ci(ref + 0.01, ref, 40)
    assert abs(lo - hi) < 1e-9 and abs(lo - 100 * (np.exp(0.01) - 1)) < 1e-9
    assert "ppl_change_pct_ci95" not in summarize(ref, np.zeros(ref.size), ref, np.zeros(ref.size))


def test_quant_quality_rejects_unknown_llama_type_before_measuring(monkeypatch, tmp_path):
    """예전엔 모델을 읽고 기준 · F16 · Q8_0 · Q4_0을 다 잰 뒤에야 AttributeError로 죽었고 결과도 남지 않았다."""
    import types

    from evals import quant_quality

    fake = types.ModuleType("llama_cpp")
    fake.LLAMA_FTYPE_MOSTLY_Q4_K_M = 15
    fake.LLAMA_FTYPE_MOSTLY_Q6_K = 18
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    quant_quality.check_llama_types(["q4_k_m", "Q6_K"])
    monkeypatch.setattr(quant_quality, "load_hf_model", lambda *a, **k: pytest.fail("측정을 시작했다"))
    monkeypatch.setattr(sys, "argv", ["quant_quality", "--llama-types", "q4_k_m", "q4_km",
                                      "--out", str(tmp_path / "q.json")])
    with pytest.raises(SystemExit, match="q4_km"):
        quant_quality.main()


def test_quant_quality_cli_on_tiny_checkpoint(llama_cpp, tmp_path, real_tok, monkeypatch):
    """--ckpt 경로를 끝까지: PyTorch fp32 기준과 llama.cpp로 읽은 F16 · Q8_0 · Q4_0을 같은 토큰으로 잰다.
    F16은 기준과 사실상 같고, 비트를 줄일수록 기준에서 멀어진다."""
    import sys

    import tokenizer.compare
    from configs.ci_eval import model as cfg
    from evals import quant_quality

    torch.manual_seed(0)
    torch.save({"model": _random_gpt(cfg).state_dict(), "step": 1, "config": "ci_eval"}, tmp_path / "m.pt")
    text = "대한민국은 동아시아의 한반도 남부에 있는 나라이다. 수도는 서울특별시이며 국화는 무궁화이다. " * 30
    monkeypatch.setattr(tokenizer.compare, "_stream", lambda *a, **k: [text, text[::2]])
    out = tmp_path / "q.json"
    monkeypatch.setattr(sys, "argv", ["quant_quality", "--ckpt", str(tmp_path / "m.pt"), "--ctx", "32",
                                      "--max-chunks", "6", "--threads", "2", "--llama-types", "q4_k_m",
                                      "--torch-check", "--out", str(out)])
    quant_quality.main()
    res = json.load(open(out, encoding="utf-8"))["results"]
    # 교차 확인: llama.cpp가 읽은 Q4_0 GGUF는 fp32 기준보다, 같은 양자화 가중치를 넣은 PyTorch 모델에 훨씬
    # 가깝다 — 파일의 블록 배치·스케일·텐서별 타입이 의도대로 읽힌다는 뜻이다(예전 검사는 fp32와의 상관 > 0.8뿐).
    # 남는 차이는 llama.cpp가 양자화 가중치와 곱할 때 활성값도 8비트 블록으로 바꾸는 데서 온다. Q8_0은 가중치
    # 오차와 그 오차가 비슷한 크기라 '더 가깝다'까지만 본다
    assert res["q4_0"]["vs_torch_dequant"]["mean_abs_nll_diff"] < res["q4_0"]["mean_abs_nll_diff"] / 3, res["q4_0"]
    assert res["q8_0"]["vs_torch_dequant"]["mean_abs_nll_diff"] < res["q8_0"]["mean_abs_nll_diff"], res["q8_0"]
    assert all(res[q]["vs_torch_dequant"]["top1_agreement"] > 0.9 for q in ("q8_0", "q4_0"))
    assert res["q4_0"]["torch_dequant"]["mean_abs_nll_diff"] > res["q8_0"]["torch_dequant"]["mean_abs_nll_diff"]
    assert "torch_dequant" not in res["f16"]
    assert set(res) == {"torch_fp32", "f16", "q8_0", "q4_0", "llama:q4_k_m"} and res["torch_fp32"]["tokens"] == 6 * 31
    # llama.cpp 자체 양자화기로 만든 K-양자화도 같은 묶음으로 잰다 (F16보다 작고, 기준에서 조금 벗어난다)
    assert res["llama:q4_k_m"]["bytes"] < res["q8_0"]["bytes"] and res["llama:q4_k_m"]["mean_abs_nll_diff"] > 0
    assert res["f16"]["mean_abs_nll_diff"] < res["q8_0"]["mean_abs_nll_diff"] < res["q4_0"]["mean_abs_nll_diff"]
    assert res["f16"]["top1_agreement"] > 0.9 and abs(res["f16"]["ppl_change_pct"]) < 1.0
    assert res["q4_0"]["bytes"] < res["q8_0"]["bytes"] < res["f16"]["bytes"]
    lo, hi = res["q4_0"]["ppl_change_pct_ci95"]
    assert lo <= res["q4_0"]["ppl_change_pct"] <= hi


def test_bench_infer_with_gguf(llama_cpp, tmp_path):
    """추론 벤치의 GGUF 구간: 실제 토크나이저 vocab의 작은 모델을 타입별로 내보내 llama.cpp로 잰다."""
    out = tmp_path / "bench.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bench_infer.py"), "--config", "ci_eval", "--reps", "1",
                        "--threads", "2", "--history", "200", "--types", "f16", "q4_0", "--out", str(out)],
                       capture_output=True, text=True, timeout=300, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": ROOT})
    assert r.returncode == 0, r.stderr[-2000:]
    g = json.load(open(out, encoding="utf-8"))["gguf"]
    assert set(g) == {"f16", "q4_0"} and g["q4_0"]["bytes"] < g["f16"]["bytes"]
    assert all(v["decode_tok_s"] > 0 for v in g.values())
