import json
import os
import shutil
import subprocess
import sys

WORK_DIR = "/kaggle/working/work"


def find_input_dir():
    candidates = [
        "/kaggle/input/iicpc-gdn-kernels-code",
        "/kaggle/input/datasets/srishnth/iicpc-gdn-kernels-code",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    for root, dirs, _ in os.walk("/kaggle/input"):
        if "gdn_kernel_challenge" in dirs:
            return root
    raise FileNotFoundError(f"Dataset not found under /kaggle/input: {os.listdir('/kaggle/input')}")


def run(cmd, cwd=None, check=True):
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, text=True)
    if check and res.returncode != 0:
        print(f"!!! Command failed with code {res.returncode}", flush=True)
    return res.returncode


def main():
    run(["nvidia-smi"], check=False)

    import torch
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Device: {torch.cuda.get_device_name(0)}", flush=True)

    input_dir = find_input_dir()
    print(f"Found dataset at: {input_dir}", flush=True)
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    shutil.copytree(input_dir, WORK_DIR)

    bench_dir = os.path.join(WORK_DIR, "gdn_kernel_challenge")
    sub_dir = os.path.join(WORK_DIR, "my_submission")

    # Install only missing lightweight packages (keep Kaggle's preinstalled torch)
    run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub"], check=False)

    # Download Qwen/Qwen3.5-0.8B
    from huggingface_hub import snapshot_download
    model_path = snapshot_download("Qwen/Qwen3.5-0.8B")
    os.environ["GDN_MODEL_PATH"] = model_path
    print(f"Model cached at: {model_path}", flush=True)

    # Quick diagnostic: (1) check FastBackbone NaN source on dev_test_set, (2) time gdn_prefill stages
    sys.path.insert(0, bench_dir)
    sys.path.insert(0, sub_dir)
    import gdn_prefill_triton as gp
    import solution as sol
    from gdnbench import reference, load_dims, model_path
    from gdnbench.weights import load_weights
    from gdnbench.backbone import SlotBackbone
    from gdnbench.slots import baseline_slots

    # 1. Check FastBackbone vs SlotBackbone on first batch of dev_test_set
    mp = model_path()
    w = load_weights(mp)
    dims = load_dims(mp)
    base_bb = SlotBackbone(w, dims, baseline_slots())
    fast_bb = sol.Backbone(w, dims)
    with open(os.path.join(bench_dir, "data", "dev_test_set.json")) as f:
        batches = json.load(f)
    b0 = batches[0]
    p_ids = torch.tensor(b0["prompt"], device="cuda", dtype=torch.long)
    c_ids = torch.tensor(b0["continuation"], device="cuda", dtype=torch.long)
    max_len = p_ids.shape[1] + c_ids.shape[1]
    l_base = base_bb.prefill(p_ids, max_len)
    l_fast = fast_bb.prefill(p_ids, max_len)
    print(f"PREFILL finite={torch.isfinite(l_fast).all().item()} max_diff={(l_base - l_fast).abs().max().item():.4f}", flush=True)
    for step in range(min(3, c_ids.shape[1])):
        lb = base_bb.decode(c_ids[:, step])
        lf = fast_bb.decode(c_ids[:, step])
        print(f"DECODE step={step} finite={torch.isfinite(lf).all().item()} max_diff={(lb - lf).abs().max().item():.4f}", flush=True)

    # 2. Time gdn_prefill stages on 1x4096
    B, T, H, D, C = 1, 4096, 16, 128, 6144
    qkv = torch.randn(B, T, C, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda", dtype=torch.float32)
    dt_bias = torch.randn(H, device="cuda", dtype=torch.float32)
    for _ in range(3):
        sol.gdn_prefill(qkv, a, b, A_log, dt_bias)
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    n_chunks = 64
    T_pad = 4096
    BH = 16
    N = 1024
    q_h = torch.empty((B, H, T_pad, D), device="cuda", dtype=torch.float16)
    k_h = torch.empty((B, H, T_pad, D), device="cuda", dtype=torch.float16)
    v_h = torch.empty((B, H, T_pad, D), device="cuda", dtype=torch.float16)
    g_f = torch.empty((B, H, T_pad), device="cuda", dtype=torch.float32)
    beta_f = torch.empty((B, H, T_pad), device="cuda", dtype=torch.float32)
    qd = torch.empty_like(q_h); kd = torch.empty_like(k_h); vb = torch.empty_like(v_h); kbe = torch.empty_like(k_h); kb = torch.empty_like(k_h)
    decay = torch.empty((N, 64, 64), device="cuda", dtype=torch.float32)
    gc_last = torch.empty((B, H, n_chunks), device="cuda", dtype=torch.float32)
    o_out = torch.empty((B, T, H, D), device="cuda", dtype=torch.bfloat16)
    state_out = torch.empty((B, H, D, D), device="cuda", dtype=torch.float32)
    ev[0].record()
    sol._prepare_gdn_prefill(qkv, a, b, A_log, dt_bias, q_h, k_h, v_h, g_f, beta_f, B, T, T_pad, H, D)
    ev[1].record()
    gp._chunk_decay_prep_kernel[(n_chunks, BH)](q_h, k_h, v_h, g_f, beta_f, qd, kd, vb, kbe, kb, decay, gc_last, T_pad, n_chunks, D=D, C=64, K_BLK=64, num_warps=4)
    ev[2].record()
    k_t = k_h.view(N, 64, D).transpose(-1, -2)
    A = torch.bmm(kb.view(N, 64, D), k_t).float() * decay
    attn = (torch.bmm(q_h.view(N, 64, D), k_t).float() * decay).to(torch.float16)
    ev[3].record()
    rhs = torch.cat([vb.view(N, 64, D), kbe.view(N, 64, D)], dim=-1).float()
    uw = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True).to(torch.float16)
    u = uw[..., :D].contiguous().view(B, H, T_pad, D)
    w = uw[..., D:].contiguous().view(B, H, T_pad, D)
    ev[4].record()
    gp._chunk_state_fwd_kernel[(2, BH)](u, w, qd, kd, attn, gc_last, o_out, state_out, T, T_pad, n_chunks, H, D=D, V_BLOCK=64, C=64, num_warps=8)
    ev[5].record()
    reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    ev[6].record()
    torch.cuda.synchronize()
    for i, name in enumerate(["prepare_cuda", "decay_prep", "bmm_A_attn", "solve_tri", "chunk_state_fwd", "reference_total"]):
        print(f"STAGE {name:<18}: {ev[i].elapsed_time(ev[i+1]):.3f} ms", flush=True)

    # 3. Also run quick e2e evaluation on fixed FastBackbone
    rc = run(
        [sys.executable, "evaluate.py", sub_dir, "--e2e-only", "--quick", "--out", "/kaggle/working/score_e2e_quick.json"],
        cwd=bench_dir,
        check=False,
    )
    if os.path.exists("/kaggle/working/score_e2e_quick.json"):
        with open("/kaggle/working/score_e2e_quick.json") as f:
            print("E2E_QUICK:", json.dumps(json.load(f).get("e2e", {}), indent=2), flush=True)
    return

    if os.path.exists("/kaggle/working/score.json"):
        with open("/kaggle/working/score.json") as f:
            data = json.load(f)
        print("\n=== SCORE SUMMARY ===", flush=True)
        print(json.dumps(data.get("summary", data), indent=2)[:4000], flush=True)

    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
