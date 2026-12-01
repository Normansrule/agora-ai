//! agora-glass against the answers in tests/vectors/glass, written by reference/glass/make_glass_vectors.py from
//! independent Python code (NumPy, the gguf package, and Hugging Face's tokenizers).

use std::fs;
use std::path::PathBuf;

use agora_glass::sample::Sampler;
use agora_glass::{chatml, generate, gguf, quant, Model, Skeleton, Stop, Tokenizer, TraceLevel};
use serde_json::Value as J;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/vectors/glass")
}
fn json(name: &str) -> J {
    serde_json::from_str(&fs::read_to_string(dir().join(name)).expect("vector file")).expect("valid JSON")
}
fn file(name: &str) -> Vec<u8> {
    fs::read(dir().join(name)).expect("test model")
}
fn f(v: &J) -> f32 {
    v.as_f64().expect("number") as f32
}

#[test]
fn quant_blocks_decode_to_the_reference_values() {
    for case in json("quants.json").as_array().unwrap() {
        let kind = case["type_id"].as_u64().unwrap() as u32;
        let bytes: Vec<u8> = case["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect();
        let want: Vec<f32> = case["values"].as_array().unwrap().iter().map(f).collect();
        let mut got = vec![0f32; want.len()];
        quant::dequantize(kind, &bytes, &mut got).unwrap_or_else(|e| panic!("{}: {e:?}", case["type"]));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.to_bits() == w.to_bits() || (g - w).abs() <= 1e-6 * w.abs().max(1.0), "{} value {i}: {g} vs {w}", case["type"]);
        }
    }
}

#[test]
fn gguf_files_read_as_the_gguf_package_reads_them() {
    for d in json("gguf.json").as_array().unwrap() {
        let bytes = file(d["file"].as_str().unwrap());
        let g = gguf::parse(&bytes).unwrap();
        assert_eq!(g.data_start as u64, d["data_start"].as_u64().unwrap(), "{}", d["file"]);
        assert_eq!(g.tensors.len() as u64, d["tensor_count"].as_u64().unwrap());
        for (t, w) in g.tensors.iter().zip(d["tensors"].as_array().unwrap()) {
            assert_eq!(t.name, w["name"].as_str().unwrap());
            assert_eq!(t.kind as u64, w["type"].as_u64().unwrap(), "{}", t.name);
            let dims: Vec<u64> = w["dims"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            assert_eq!(t.dims, dims, "{}", t.name);
            assert_eq!(t.offset, w["offset"].as_u64().unwrap(), "{}", t.name);
            assert_eq!(t.byte_len().unwrap() as u64, w["bytes"].as_u64().unwrap(), "{}", t.name);
        }
        for (k, v) in d["metadata"].as_object().unwrap() {
            let got = g.get(k).unwrap_or_else(|| panic!("missing {k}"));
            match v {
                J::String(s) => assert_eq!(got.as_str(), Some(s.as_str()), "{k}"),
                J::Number(n) => assert!((got.as_f64().unwrap() - n.as_f64().unwrap()).abs() <= 1e-6 * n.as_f64().unwrap().abs().max(1.0), "{k}"),
                _ => {}
            }
        }
        let tokens = g.get("tokenizer.ggml.tokens").and_then(gguf::Value::as_array).unwrap();
        assert_eq!(tokens.len() as u64, d["token_count"].as_u64().unwrap());
    }
}

#[test]
fn damaged_files_are_errors_not_crashes() {
    let bytes = file("tiny-q8_0.gguf");
    for cut in [0, 3, 4, 8, 20, 100, 1000, 10_000, bytes.len() - 1] {
        assert!(gguf::parse(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    let mut lie = bytes.clone();
    lie[8..16].copy_from_slice(&u64::MAX.to_le_bytes()); // a tensor count no file could hold
    assert!(gguf::parse(&lie).is_err());
    assert_eq!(gguf::parse(b"GGML\0\0\0\0").unwrap_err(), gguf::GgufError::NotGguf);
}

#[test]
fn tokenizer_matches_hugging_face_tokenizers() {
    let bytes = file("tiny-f32.gguf");
    let g = gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let t = json("tokens.json");
    assert_eq!(tok.vocab_size() as u64, t["vocab_size"].as_u64().unwrap());
    for case in t["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(tok.encode(text), want, "encoding {text:?}");
        assert_eq!(tok.decode(&want), case["decoded"].as_str().unwrap(), "decoding {text:?}");
    }
}

#[test]
fn forward_pass_matches_the_numpy_reference() {
    let fw = json("forward.json");
    let tol = &fw["tolerance"];
    let (tl, ta, tn) = (f(&tol["logits_abs"]), f(&tol["attention_abs"]), f(&tol["norm_rel"]));
    let ids: Vec<u32> = fw["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    for (name, exp) in fw["files"].as_object().unwrap() {
        let bytes = file(name);
        let (model, g) = Model::load(&bytes).unwrap();
        assert!(model.tied(), "the test models share embedding and output weights, as SmolLM2 does");
        let mut s = model.session();
        let mut last = None;
        for (pos, &id) in ids.iter().enumerate() {
            let st = s.step(id, TraceLevel::Full).unwrap();
            for (eid, el) in exp["top5"][pos]["ids"].as_array().unwrap().iter().zip(exp["top5"][pos]["logits"].as_array().unwrap()) {
                let got = st.logits[eid.as_u64().unwrap() as usize];
                assert!((got - f(el)).abs() < tl, "{name} position {pos} token {eid}: {got} vs {el}");
            }
            last = Some(st);
        }
        let last = last.unwrap();
        for (i, w) in exp["last_logits"].as_array().unwrap().iter().enumerate() {
            assert!((last.logits[i] - f(w)).abs() < tl, "{name} last logit {i}");
        }
        for (l, layer) in last.layers.iter().enumerate() {
            for (h, row) in layer.attention.iter().enumerate() {
                for (t, p) in row.iter().enumerate() {
                    assert!((p - f(&exp["attention_last"][l][h][t])).abs() < ta, "{name} layer {l} head {h} key {t}");
                }
            }
            let rn = f(&exp["resid_norm_last"][l]);
            assert!((layer.resid_norm - rn).abs() <= tn * rn, "{name} layer {l} residual size");
            let dn = f(&exp["delta_norm_last"][l]);
            assert!((layer.delta_norm - dn).abs() <= tn * dn, "{name} layer {l} change size");
            let lens: Vec<u64> = model.lens(layer.resid.as_ref().unwrap(), 3).iter().map(|(id, _)| *id as u64).collect();
            let want: Vec<u64> = exp["lens_last"][l]["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            assert_eq!(lens, want, "{name} logit lens after layer {l}");
        }
        // greedy continuation
        let mut next = agora_glass::sample::argmax(&last.logits);
        let mut greedy = Vec::new();
        for _ in 0..exp["greedy"].as_array().unwrap().len() {
            greedy.push(next as u64);
            next = agora_glass::sample::argmax(&s.step(next, TraceLevel::Off).unwrap().logits);
        }
        let want: Vec<u64> = exp["greedy"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        assert_eq!(greedy, want, "{name} greedy continuation");
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let ids32: Vec<u32> = want.iter().map(|&x| x as u32).collect();
        assert_eq!(tok.decode(&ids32), exp["greedy_text"].as_str().unwrap());
        // rewinding and replaying gives the same answer
        s.rewind(ids.len() - 1);
        let again = s.step(*ids.last().unwrap(), TraceLevel::Off).unwrap();
        assert_eq!(again.logits, last.logits, "{name} replay after rewind");
    }
}

#[test]
fn skeleton_describes_the_test_model() {
    let bytes = file("tiny-q8_0.gguf");
    let g = gguf::parse(&bytes).unwrap();
    let s = Skeleton::from_gguf(&g);
    let cfg = &json("forward.json")["config"];
    assert_eq!(s.architecture, "llama");
    assert_eq!(s.layers, cfg["layers"].as_u64());
    assert_eq!(s.width, cfg["width"].as_u64());
    assert_eq!(s.heads, cfg["heads"].as_u64());
    assert_eq!(s.kv_heads, cfg["kv_heads"].as_u64());
    assert_eq!(s.head_dim, cfg["head_dim"].as_u64());
    assert_eq!(s.vocab, cfg["vocab"].as_u64());
    let embed = s.tensors.iter().find(|t| t.role == "embedding").unwrap();
    assert_eq!(embed.kind, "Q8_0");
    assert_eq!(s.tensors.iter().filter(|t| t.layer == Some(1)).count(), 9);
}

#[test]
fn generation_from_a_chatml_prompt_matches_the_reference() {
    let fw = json("forward.json");
    let prompt = chatml(&[("user", "Which answer is best?")]);
    let t = json("tokens.json");
    let case = t["cases"].as_array().unwrap().iter().find(|c| c["text"].as_str() == Some(prompt.as_str())).expect("the vectors tokenize this prompt");
    let want_prompt: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let fw_ids: Vec<u32> = fw["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(want_prompt, fw_ids, "forward.json was run on this very prompt");
    for name in ["tiny-f32.gguf", "tiny-q8_0.gguf"] {
        let bytes = file(name);
        let (model, g) = Model::load(&bytes).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let exp = &fw["files"][name];
        let n = exp["greedy"].as_array().unwrap().len();
        let mut steps = Vec::new();
        let gen = generate(&model, &tok, &prompt, n, &mut Sampler::greedy(), TraceLevel::Summary, &mut |s| steps.push(s.clone())).unwrap();
        let want: Vec<u32> = exp["greedy"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(gen.ids, want, "{name}");
        assert_eq!(gen.stop, Stop::MaxTokens);
        assert_eq!(gen.prompt_tokens, fw_ids.len());
        assert_eq!(gen.text, exp["greedy_text"].as_str().unwrap());
        assert_eq!(steps.len(), n);
        assert_eq!(steps[0].pos, fw_ids.len());
        assert_eq!(steps[0].candidates[0].id, want[0], "greedy picks the top candidate");
        assert!(steps.iter().all(|s| s.candidates.len() == 5 && s.prob > 0.0 && s.prob <= 1.0));
        assert_eq!(steps[0].layers.len(), 2, "the first step carries the prompt's last layer traces");
    }
}
