import argparse
from datetime import datetime, timezone

from bench.files import file_hash, read, write
from bench.server import gpu
from .plan import BASE, checked, initialize
from .policy import E


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("preflight","development","confirmation","report","verify"))
    parser.add_argument("campaign",nargs="?")
    args=parser.parse_args()
    if args.action=="preflight":
        print(initialize().name,flush=True)
        return
    if not args.campaign:
        parser.error("Supply the ID printed by preflight")
    campaign=BASE/args.campaign
    plan=checked(campaign)
    if args.action in ("development","confirmation"):
        from .collection import collect
        confirming=args.action=="confirmation"
        try:
            collect(campaign,plan,confirming)
        finally:
            write(campaign/("gpu-after-confirmation.json" if confirming else "gpu-after-development.json"),
                  {"utc":datetime.now(timezone.utc).isoformat(),"sharing":"desktop-shared",**gpu()})
        if not confirming:
            from .analysis import development_gate
            gate=development_gate(campaign,plan)
            if not gate["passed"]:
                raise SystemExit("Development gate failed; inspect development-gate.json")
            seal={"passed":True,"candidate":plan["configs"][E],"warmup":plan["warmup"],"plan_sha256":file_hash(campaign/"plan.json"),
                  "gate_sha256":file_hash(campaign/"development-gate.json")}
            if (campaign/"freeze.json").exists():
                assert read(campaign/"freeze.json")==seal
            else:
                write(campaign/"freeze.json",seal)
    elif args.action=="report":
        from .report import report
        report(campaign,plan)
    else:
        from .report import verify_campaign
        verify_campaign(campaign,plan)


if __name__=="__main__":
    main()
