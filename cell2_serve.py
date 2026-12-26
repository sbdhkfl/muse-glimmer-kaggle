import subprocess, time, os, glob, urllib.request, re, pathlib

model_path = "/tmp/models/Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf"
assert os.path.exists(model_path), "model not found - run cell 1 first"
bins = glob.glob("/tmp/llama/**/llama-server", recursive=True)
assert bins, "llama-server not found - run cell 1 first"
llama_bin = bins[0]
lib_dirs = list({os.path.dirname(llama_bin)} | {os.path.dirname(p) for p in glob.glob("/tmp/llama/**/*.so*", recursive=True)})
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])

has_gpu = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

subprocess.run(["pkill", "-f", "llama-server"], check=False)
subprocess.run(["pkill", "-f", "cloudflared"], check=False)
time.sleep(2)

# Text-only: mainline llama.cpp b13526 supports Muse Glimmer text. Vision/video (--mmproj) needs pending upstream PRs and is not used here.
cmd = [llama_bin, "-m", model_path, "--host", "127.0.0.1", "--port", "8080", "-c", "32768", "--jinja",
       "--alias", "muse-glimmer-1.5-30b-abliterated"]
if has_gpu:
    cmd += ["-ngl", "99", "--tensor-split", "1,1", "-fa", "on"]
else:
    cmd += ["-t", str(max(4, (os.cpu_count() or 8) // 2)), "-fa", "on"]

print("GPU" if has_gpu else "CPU", "mode", flush=True)
log = open("/tmp/llama_server.log", "w")
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
print("PID", proc.pid, "waiting for http://127.0.0.1:8080/health ...", flush=True)

ready = False
for i in range(900):
    if proc.poll() is not None:
        print("EXITED", proc.returncode, flush=True)
        print(open("/tmp/llama_server.log").read()[-2000:], flush=True)
        break
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as r:
            if r.status == 200:
                print("READY after", i * 2, "seconds", flush=True)
                ready = True
                break
    except Exception:
        pass
    time.sleep(2)

if ready:
    tlog = open("/tmp/cloudflared.log", "w")
    subprocess.Popen(["/usr/local/bin/cloudflared", "tunnel", "--url", "http://127.0.0.1:8080", "--no-autoupdate"], stdout=tlog, stderr=subprocess.STDOUT)
    url = None
    for _ in range(60):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", pathlib.Path("/tmp/cloudflared.log").read_text(errors="ignore"))
        if m:
            url = m.group(0)
            break
        time.sleep(1)
    print("MUSE_URL:", url, flush=True)
    print("OpenAI base URL:", (url + "/v1") if url else "not found - see /tmp/cloudflared.log", flush=True)
else:
    print("Server did not become ready - see /tmp/llama_server.log", flush=True)
