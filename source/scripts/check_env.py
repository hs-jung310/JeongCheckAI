"""1-1 환경 확인: PyTorch·PaddlePaddle이 GPU(RTX 5060 Ti, sm_120)에서 실제로 연산되는지 확인한다.

실행: uv run python scripts/check_env.py
"""

import sys
import time


def check_torch() -> bool:
    import torch

    print(f"[torch] {torch.__version__}, CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("[torch] CUDA 사용 불가")
        return False
    print(f"[torch] {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
    x = torch.randn(2048, 2048, device="cuda")
    start = time.perf_counter()
    y = (x @ x).sum().item()
    torch.cuda.synchronize()
    print(f"[torch] matmul OK ({time.perf_counter() - start:.3f}s, sum={y:.1f})")
    return True


def check_paddle() -> bool:
    import paddle

    print(f"[paddle] {paddle.__version__}, CUDA build {paddle.version.cuda()}, cuDNN {paddle.version.cudnn()}")
    if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() == 0:
        print("[paddle] CUDA 사용 불가")
        return False
    paddle.set_device("gpu:0")
    x = paddle.randn([2048, 2048])
    start = time.perf_counter()
    y = float(paddle.matmul(x, x).sum())
    print(f"[paddle] matmul OK ({time.perf_counter() - start:.3f}s, sum={y:.1f})")
    return True


def main() -> int:
    results = {}
    for name, fn in [("torch", check_torch), ("paddle", check_paddle)]:
        try:
            results[name] = fn()
        except Exception as e:  # 환경 확인용이므로 모든 오류를 보고하고 계속 진행
            print(f"[{name}] 오류: {type(e).__name__}: {e}")
            results[name] = False
    print("\n결과:", ", ".join(f"{k}={'GPU OK' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
