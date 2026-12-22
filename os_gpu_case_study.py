"""Studi kasus OS: eksekusi sekuensial, konkuren, dan paralel untuk inferensi AI.

Model: ResNet-18 (PyTorch). Data: CIFAR-10 (test set).
Jalankan per bagian di Colab:  !python -u os_gpu_case_study.py gpu
Bagian: cpu, gpu, sadar, paralel
"""
import csv, gc, hashlib, os, queue, subprocess, sys, threading, time

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import torchvision

BATCH = 128
TASK_SIZE = 256
N_WORKERS = 3
GPU_SLOTS = 2  # maksimum thread yang memakai GPU bersamaan


def build_tasks():
    """Prioritas: angka lebih kecil dikerjakan lebih dulu."""
    data = torchvision.datasets.CIFAR10("./data", train=False, download=True).data
    tasks = []
    for i in range(8):
        start = i * TASK_SIZE
        tasks.append({"id": i, "priority": i % 3, "fault": None,
                      "images": data[start:start + TASK_SIZE].copy()})
    tasks[5]["images"] = tasks[1]["images"].copy()  # input duplikat
    tasks[6]["fault"] = "corrupt"                   # input rusak
    tasks[7]["fault"] = "oom"                       # OOM yang disimulasikan
    return tasks


def load_model(device):
    weights = torchvision.models.ResNet18_Weights.DEFAULT
    return torchvision.models.resnet18(weights=weights).eval().to(device)


def infer(model, images, device, batch, amp, corrupt=False):
    preds = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).float() / 255
        if corrupt:
            x[0, 0, 0, 0] = float("nan")
        if not torch.isfinite(x).all():
            raise ValueError("input tidak valid (NaN/Inf)")
        x = F.interpolate(x.to(device), size=128, mode="bilinear", align_corners=False)
        with torch.inference_mode(), torch.autocast("cuda", enabled=amp and device == "cuda"):
            preds.extend(model(x).argmax(1).cpu().tolist())
    return preds


def process_task(model, task, device, amp):
    """Selalu mengembalikan status, sehingga satu task gagal tidak mematikan worker."""
    result = {"id": task["id"], "status": "ok", "error": "", "n": 0,
              "done_at": 0.0}
    batch = task.get("batch", BATCH)
    inject_oom = task["fault"] == "oom"
    while True:
        try:
            if inject_oom:
                inject_oom = False
                raise torch.cuda.OutOfMemoryError("OOM simulasi")
            preds = infer(model, task["images"], device, batch, amp,
                          corrupt=task["fault"] == "corrupt")
            result["n"] = len(preds)
            break
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            if batch <= 16:
                result.update(status="gagal", error=str(e))
                break
            batch //= 2  # fallback: perkecil batch lalu coba lagi
            result.update(status="pulih", error=f"OOM, batch diturunkan ke {batch}")
        except Exception as e:
            result.update(status="gagal", error=str(e))
            break
    result["done_at"] = time.time()
    return result


# ---------- Strategi eksekusi ----------
def run_sequential(tasks, device, amp):
    model = load_model(device)
    return [process_task(model, t, device, amp)
            for t in sorted(tasks, key=lambda t: (t["priority"], t["id"]))]


def run_threads(tasks, device, amp):
    """Konkuren: beberapa thread, satu model, satu GPU."""
    model = load_model(device)
    jobs = queue.PriorityQueue()
    for t in tasks:
        jobs.put((t["priority"], t["id"], t))
    slots = threading.Semaphore(GPU_SLOTS)
    lock = threading.Lock()
    results = []

    def worker():
        while True:
            try:
                _, _, task = jobs.get_nowait()
            except queue.Empty:
                return
            with slots:
                r = process_task(model, task, device, amp)
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(N_WORKERS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def run_vram_aware(tasks, device, amp):
    """Konkuren dengan admission control: jumlah task aktif mengikuti sisa anggaran VRAM."""
    model = load_model(device)

    # Probe: ukur kebutuhan memori tambahan untuk tiap ukuran batch
    cost = {}
    for b in (64, 128, 256):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        infer(model, tasks[0]["images"][:b], device, b, amp)
        cost[b] = (torch.cuda.max_memory_allocated() - base) / 2**20
    budget = 1.5 * cost[256]
    torch.cuda.reset_peak_memory_stats()
    print(f"\nBiaya per batch (MB): {cost}, anggaran: {budget:.0f} MB")

    jobs = queue.PriorityQueue()
    for t in tasks:
        task = {**t, "batch": (64, 128, 256)[t["id"] % 3]}
        jobs.put((task["priority"], task["id"], task))
    cond = threading.Condition()
    used = [0.0]
    results = []

    def worker():
        while True:
            try:
                _, _, task = jobs.get_nowait()
            except queue.Empty:
                return
            need = cost[task["batch"]]
            with cond:
                cond.wait_for(lambda: used[0] + need <= budget)
                used[0] += need
            try:
                r = process_task(model, task, device, amp)
            finally:
                with cond:
                    used[0] -= need
                    cond.notify_all()
            with cond:
                results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(N_WORKERS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


_worker = {}


def _init_worker(device, amp):
    if device == "cpu":
        torch.set_num_threads(1)  # cegah perebutan core antar proses
    _worker.update(model=load_model(device), device=device, amp=amp)


def _run_in_worker(task):
    return process_task(_worker["model"], task, _worker["device"], _worker["amp"])


def run_processes(tasks, device, amp):
    """Paralel: proses terpisah dengan address space masing-masing."""
    ordered = sorted(tasks, key=lambda t: (t["priority"], t["id"]))
    ctx = mp.get_context("spawn")  # wajib spawn agar aman dengan CUDA
    with ctx.Pool(N_WORKERS, _init_worker, (device, amp)) as pool:
        return list(pool.imap_unordered(_run_in_worker, ordered, chunksize=1))


# ---------- Pengukuran ----------
def gpu_used_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().split()[0])


def measure(name, fn, tasks, device, amp=False, dedupe=False):
    gc.collect()
    if device == "cuda" and fn is not run_processes:  # pemanasan, tidak dihitung
        infer(load_model(device), tasks[0]["images"][:BATCH], device, BATCH, amp)
        gc.collect()
    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_used_mb())
            time.sleep(0.1)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sampler = threading.Thread(target=sample)
        sampler.start()

    start, t0 = time.time(), time.perf_counter()
    duplicates = {}
    if dedupe:  # hindari komputasi ulang untuk input identik
        seen, unique = {}, []
        for t in tasks:
            key = (hashlib.sha256(t["images"].tobytes()).hexdigest(), t["fault"])
            if key in seen:
                duplicates[t["id"]] = seen[key]
            else:
                seen[key] = t["id"]
                unique.append(t)
        tasks = unique
    results = fn(tasks, device, amp)
    by_id = {r["id"]: r for r in results}
    for dup, original in duplicates.items():
        results.append({**by_id[original], "id": dup, "status": "cache"})
    elapsed = time.perf_counter() - t0

    if device == "cuda":
        stop.set()
        sampler.join()

    print(f"\n=== {name} ===")
    for r in sorted(results, key=lambda r: r["done_at"]):
        print(f"  task {r['id']}: {r['status']:6} n={r['n']:5} "
              f"selesai t={r['done_at'] - start:6.2f}s {r['error']}")

    # Alokasi tensor hanya terlihat dari proses utama (sekuensial dan thread)
    tensor_mb = ""
    if device == "cuda" and fn is not run_processes:
        tensor_mb = round(torch.cuda.max_memory_allocated() / 2**20)
    return {"strategi": name, "waktu_s": round(elapsed, 2),
            "vram_tensor_mb": tensor_mb,
            "vram_device_mb": peak[0] if device == "cuda" else "",
            "gagal": sum(r["status"] == "gagal" for r in results)}


def main():
    parts = ("paralel", "cpu", "gpu", "sadar")
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part not in parts:
        sys.exit(f"Pilih salah satu bagian: {', '.join(parts)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if part != "cpu" and device != "cuda":
        sys.exit("Bagian ini butuh GPU.")
    tasks = build_tasks()
    load_model("cpu")  # unduh bobot sekali sebelum pengukuran

    def run(*args, **kwargs):
        print(f"Mulai: {args[0]} ...", flush=True)
        row = measure(*args, **kwargs)
        print(row, flush=True)
        new_file = not os.path.exists("hasil.csv")
        with open("hasil.csv", "a", newline="") as f:  # simpan per strategi
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    if part == "paralel":
        run("paralel GPU (multiproses)", run_processes, tasks, device)
    elif part == "cpu":
        run("sekuensial CPU", run_sequential, tasks, "cpu")
        run("paralel CPU (multiproses)", run_processes, tasks, "cpu")
    elif part == "gpu":
        run("sekuensial GPU", run_sequential, tasks, device)
        run("konkuren GPU (thread)", run_threads, tasks, device)
        run("konkuren GPU teroptimasi", run_threads, tasks, device,
            amp=True, dedupe=True)
    else:
        run("konkuren GPU sadar VRAM", run_vram_aware, tasks, device,
            amp=True, dedupe=True)


if __name__ == "__main__":
    main()
