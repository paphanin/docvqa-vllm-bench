import argparse
from pathlib import Path

from .plan import CAMPAIGNS, freeze


def main():
    parser = argparse.ArgumentParser(description="Matched B0/Q1 development profiling")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", help="Freeze or verify the acquisition plan")
    commands.add_parser("collect", help="Collect and analyze one fresh four-job diagnostic campaign")
    report = commands.add_parser("report", help="Rebuild one diagnostic campaign from its saved evidence")
    report.add_argument("campaign", help="Campaign ID in artifacts/matched")
    report.add_argument("--restore-profile", action="store_true", help="Also reattach this campaign's published PROFILE.md section")
    verify = commands.add_parser("verify", help="Verify report regeneration and the before/after archive audit")
    verify.add_argument("campaign")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
        return
    if args.command == "collect":
        from .collect import collect
        folder = collect()
    else:
        if Path(args.campaign).name != args.campaign:
            parser.error("Pass the campaign directory name")
        folder = CAMPAIGNS / args.campaign
    if args.command == "verify":
        from .verification import verify_campaign
        verify_campaign(folder)
        return
    from .analysis import report_campaign
    report_campaign(folder)
    if getattr(args, "restore_profile", False):
        from .verification import restore_profile
        restore_profile(folder)


if __name__ == "__main__":
    main()
