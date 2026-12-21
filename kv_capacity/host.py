"""Run each scheduled acquisition in a separate WSL invocation and journal every attempt."""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bench.files import ART, ROOT, read, rel, write
from .campaign import freeze, history, init, now

DISTRO = "Ubuntu-24.04"

def linux(*args):
    return ["wsl", "-d", DISTRO, "--cd", str(ROOT), "--exec", "bash", "-l", "kv_capacity/launch.sh", *map(str,args)]

def guest_release():
    # A running guest may already be inside a 90-second init.scope stop timer.
    # Allow a natural exit so that a fresh job receives a full guest lifetime.
    deadline = time.monotonic()+130
    while True:
        result=subprocess.check_output(["wsl","--list","--running","--quiet"])
        names=result.decode("utf-16le" if b"\x00" in result else "utf8",errors="replace").splitlines()
        if DISTRO not in [s.strip().strip("\ufeff") for s in names]:
            return
        if time.monotonic()>deadline:
            # A healthy persistent guest can serve multiple independent server processes.
            p=subprocess.run(["wsl","-d",DISTRO,"--exec","systemctl","show","init.scope","-p","ActiveState","--value"],capture_output=True,text=True)
            if p.returncode==0 and p.stdout.strip()=="active":
                return
            raise RuntimeError(f"Ubuntu guest did not release naturally, init.scope reported {p.stdout.strip()}")
        time.sleep(1)

def acquire(c, ordinals):
    for i in ordinals:
        job=read(c/"plan.json")["jobs"][i-1]
        assert not (c/"runs"/job["id"]).exists()
        guest_release()
        command=linux("kv_capacity.campaign",rel(c),"run",i)
        session=c/"sessions"/job["id"]
        session.mkdir(parents=True,exist_ok=False)
        write(session/"launch.json",{"utc":now(),"cmd":command,"ordinal":i})
        print(f"Starting {job['id']}",flush=True)
        with (session/"driver.log").open("xb") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        write(session/"exit.json",{"utc":now(),"returncode":result.returncode})
        print(f"{job['id']} exited {result.returncode}",flush=True)
        if result.returncode:
            raise RuntimeError(f"{job['id']} exited {result.returncode}. See {rel(session)}/driver.log.")

def dev(c):
    acquire(c,(1,2))
    guest_release()
    subprocess.run(linux("kv_capacity.analysis",rel(c),"dev"),check=True)
    freeze(c)

def offline(c):
    guest_release()
    subprocess.run(linux("kv_capacity.analysis",rel(c),"primary"),check=True)
    history(c,True)
    subprocess.run(linux("kv_capacity.report",rel(c)),check=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["new","development","primary","report"])
    parser.add_argument("campaign",type=Path,nargs="?")
    args=parser.parse_args()
    if os.name!="nt":
        parser.error("use the Windows host for guest lifecycle tracking")
    if args.action=="new":
        if args.campaign:
            parser.error("new chooses its own empty, UTC-stamped campaign")
        c=ART/"kv-capacity"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-q1-c8")
        c.mkdir(parents=True,exist_ok=False)
        subprocess.run(linux("kv_capacity.campaign",rel(c),"preflight"),check=True)
        history(c,False)
        init(c)
    else:
        if not args.campaign:
            parser.error("an existing campaign path is required")
        c=args.campaign.resolve()
        assert c.parent==ART/"kv-capacity"
    if args.action in ("new","development"):
        dev(c)
    if args.action in ("new","primary"):
        acquire(c,range(3,9))
    if args.action in ("new","primary","report"):
        offline(c)

if __name__=="__main__":
    main()
