import os, sys, subprocess

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["MODAL_TOKEN_ID"] = "ak-IWs6GX9HZU9Tt6Ic41P72b"
os.environ["MODAL_TOKEN_SECRET"] = "as-p93biXenLOeGBgCp2fEGSq"

code = r'''import modal

app = modal.App("hm")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "rich",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "huggingface_hub",
        "pykalman",
        "tyro",
        "insightface",
        "onnxruntime-gpu",
        "opencv-python-headless",
        "torch",
        "torchvision",
        "numpy"
    )
    .run_commands(
        "git clone https://github.com/KwaiVGI/LivePortrait /root/LivePortrait",
        "python3 -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id=\"KwaiVGI/LivePortrait\", local_dir=\"/root/LivePortrait/pretrained_weights\")'",
        "python3 -c 'import insightface; app = insightface.app.FaceAnalysis(name=\"buffalo_l\"); app.prepare(ctx_id=-1, det_size=(640, 640))'"
    )
    .add_local_file("api_server.py", "/root/LivePortrait/api_server.py")
)

@app.function(
    image=image,
    gpu="T4",
    timeout=300,
    scaledown_window=300,
)
@modal.asgi_app()
def api():
    import os, sys
    os.chdir("/root/LivePortrait")
    sys.path.insert(0, "/root/LivePortrait")
    from api_server import app
    return app
'''

with open("modal_deploy.py", "w", encoding="utf-8") as f:
    f.write(code)

print("Deploying Modal Short-Domain App to Cloud GPU...")
subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_deploy.py"])
