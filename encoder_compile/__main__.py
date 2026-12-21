import argparse
import shutil
from datetime import datetime, timezone

from bench.files import ART, file_hash, read, write
from .plan import HERE, checked, initialize


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["preflight","development","confirmation","report","verify"])
    p.add_argument("campaign",nargs="?")
    args=p.parse_args()
    if args.action=="preflight":
        from bench.score import sanity
        sanity()
        campaign=initialize()
        snapshot=campaign/"source/frozen"
        snapshot.mkdir(parents=True)
        for filename in (*read(campaign/"plan.json")["collector_sha256"],"__main__.py"):
            shutil.copyfile(HERE/filename,snapshot/filename)
        print(campaign.name,flush=True)
        return
    if not args.campaign:
        p.error("supply the campaign ID printed by preflight")
    campaign=ART/"encoder-compile"/args.campaign
    plan=checked(campaign)
    if args.action in ("development","confirmation"):
        from .collect import collect
        from bench.server import gpu
        if any(file_hash(HERE/n)!=sha for n,sha in plan["collector_sha256"].items()):
            raise ValueError("The collection source differs from the sealed campaign plan")
        runs=campaign/"runs"
        previous=set(runs.iterdir()) if runs.exists() else set()
        try:
            collect(campaign,plan,args.action=="confirmation")
        finally:
            if runs.exists() and set(runs.iterdir())!=previous:
                write(campaign/"gpu-after.json",{"utc":datetime.now(timezone.utc).isoformat(),"source":"WSL nvidia-smi after benchmark process cleanup",
                      "sharing":"desktop-shared",**gpu()})
        if args.action=="development":
            from .analysis import development_gate
            gate=development_gate(campaign,plan)
            if gate["passed"]:
                seal={"passed":True,"plan_sha256":file_hash(campaign/"plan.json"),"gate_sha256":file_hash(campaign/"development-gate.json"),
                      "candidate":plan["configs"]["E1"],"warmup":plan["warmup"]}
                if (campaign/"freeze.json").exists():
                    assert read(campaign/"freeze.json")==seal
                else:
                    write(campaign/"freeze.json",seal)
            else:
                raise SystemExit("Development gate failed; see development-gate.json")
    elif args.action=="report":
        from .report import report
        report(campaign,plan)
    else:
        from .report import verify_campaign
        verify_campaign(campaign,plan)


if __name__=="__main__":
    main()
