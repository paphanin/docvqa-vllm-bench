import argparse
import json
import signal

from .files import ART, ROOT, write


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt("benchmark received SIGTERM")
    signal.signal(signal.SIGTERM,terminate)
    parser = argparse.ArgumentParser(description="docvqa-vllm-bench · single-document DocVQA")
    sub = parser.add_subparsers(dest="cmd", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--data-only", action="store_true")
    sub.add_parser("scorer-check")
    sub.add_parser("doctor")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--count", type=int, choices=[1, 10, 20], default=1)
    sub.add_parser("profile")
    sub.add_parser("tune")
    sub.add_parser("confirm")
    sub.add_parser("reproduce")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.cmd == "scorer-check":
        from .score import sanity
        result = sanity()
        write(ART / "setup/scorer-sanity.json", result)
        print(f"{len(result['cases'])} score cases passed; invalid joins rejected")
    elif args.cmd == "prepare":
        from .acquire import acquire
        from .data import select
        result = select(acquire())
        print(json.dumps(result, indent=2), flush=True)
        if not args.data_only:
            from .inputs import offline
            print(json.dumps(offline(), indent=2))
    elif args.cmd == "doctor":
        from .server import doctor
        print(json.dumps(doctor(), indent=2))
    elif args.cmd == "report":
        from .analysis import report
        report()
    else:
        from .study import execute
        execute(args)


if __name__ == "__main__":
    main()
