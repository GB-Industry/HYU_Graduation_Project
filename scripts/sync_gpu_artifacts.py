#!/usr/bin/env python3
"""Explicit pull-only artifact sync. Default is dry-run; never rent or upload."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def pull_command(host,source,destination,known_hosts,execute=False):
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*",host):
        raise ValueError("Require an explicit user@host; no SSH options or shell fragments")
    source=Path(source); destination=Path(destination).absolute(); known_hosts=Path(known_hosts).absolute()
    if not source.is_absolute() or ".." in source.parts or len(source.parts)<3:
        raise ValueError("Require an explicit absolute remote account path, not a home/root directory")
    if (destination!=destination.resolve() or destination.exists()
            or not destination.is_relative_to(ROOT/"outputs") or destination==ROOT/"outputs"
            or not destination.parent.is_dir() or any(destination.is_relative_to(ROOT/"outputs"/name)
                for name in ("macro2","macro2-active-v2","macro2-followup-v1","macro2-video-export-v1","macro2-gpu-v1"))):
        raise ValueError("Destination must be a new directory below an existing outputs parent")
    if known_hosts!=known_hosts.resolve() or not known_hosts.is_file():
        raise ValueError("Require an existing, verified, regular known_hosts file")
    ssh=shlex.join(["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
        "-o","UserKnownHostsFile="+str(known_hosts)])
    command=["rsync","--archive","--no-owner","--no-group","--no-perms","--no-links",
        "--protect-args","--prune-empty-dirs","--timeout=60","-e",ssh]
    if not execute: command.append("--dry-run")
    for name in ("*/","ledger.sqlite3","request.json","supervisor.json","result.json","failure.json",
                 "worker.log","metrics.jsonl","manifest.json","state.npz"):
        command.append("--include="+name)
    return command+["--exclude=*","--",host+":"+str(source).rstrip("/")+"/",str(destination)+"/"]


def verify_snapshot(directory):
    directory=Path(directory).absolute()
    ledger=directory/"ledger.sqlite3"
    if ledger!=ledger.resolve() or not ledger.is_file(): raise ValueError("Missing canonical snapshot ledger")
    with sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        jobs=[json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs")]
    if not jobs or any(j["state"] not in ("succeeded","failed","cancelled","uncertain") for j in jobs):
        raise ValueError("Sync requires a stopped account; live/reserved jobs are not a sealed snapshot")
    verified=0
    for job in jobs:
        if not re.fullmatch("[a-f0-9]{32}",job["id"]): raise ValueError("Invalid job directory")
        for name,expected in job.get("details",{}).get("files",{}).items():
            path=directory/job["id"]/name
            if not isinstance(expected,str) or path!=path.resolve() or not path.is_relative_to(directory/job["id"]):
                raise ValueError("Unsealed or aliased artifact")
            with path.open("rb") as stream: actual=hashlib.file_digest(stream,"sha256").hexdigest()
            if actual!=expected: raise ValueError("Artifact hash mismatch: "+str(path))
            verified+=1
    return dict(jobs=len(jobs),verified_files=verified,states=[j["state"] for j in jobs],
        scope="Closed snapshot integrity, not physics qualification or cloud billing verification")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",required=True)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--destination",required=True,type=Path)
    parser.add_argument("--known-hosts",required=True,type=Path)
    parser.add_argument("--execute",action="store_true",help="Explicit approved pull; omission is rsync dry-run")
    args=parser.parse_args(argv)
    command=pull_command(args.host,args.source,args.destination,args.known_hosts,args.execute)
    print(shlex.join(command),flush=True)
    subprocess.run(command,check=True,timeout=600)
    if args.execute: print(json.dumps(verify_snapshot(args.destination),indent=2))
    return 0


if __name__=="__main__": raise SystemExit(main())
