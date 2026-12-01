"""Prepare key-only SSH on the MTG-575 measurement rental."""

from decimal import Decimal
import subprocess

from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel


class Config(BaseModel):
    pass


def train(config: Config) -> None:
    with track(config=config):
        subprocess.run(
            ["sh", "-ec", """
                test -s /root/.ssh/authorized_keys
                apt-get update -qq
                DEBIAN_FRONTEND=noninteractive apt-get install -qq -y --no-install-recommends openssh-server
                mkdir -p /run/sshd
                ssh-keygen -A
                /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password
            """],
            check=True,
        )


def training_jobs() -> list[TrainingJob[Config]]:
    return [
        TrainingJob(
            name="access",
            train=train,
            config=Config(),
            seeds=(40902,),
            max_hours=0.15,
            max_usd=Decimal("0.20"),
            max_attempts=1,
        )
    ]
