"""Project-only isolated memory workspace. Keeps the existing GPU locks and source hashes."""

from adaptive_dispatch import Node
from adaptive_plan import require


class WorkingSet(Node):
    def __init__(self,root):
        super().__init__(root,"h200")
        self.pid=int((self.local/"control/inputs/keeper.pid").read_text())
        self.real=self.r
        self.r=f"{self.real}/analysis/{self.local.name}"
        self.target=f"/proc/{self.pid}/ns/mnt"
        self.guard=(f'grep -Fq " {self.real}/analysis rw,nosuid,nodev,relatime - tmpfs casr_{self.local.name} " '
                    f'/proc/{self.pid}/mountinfo || exit 76')
        self.own=f'test "$(cat {self.r}/control/keeper.pid)" = {self.pid} || exit 76'

    def sh(self,script):
        nested=f"set -eo pipefail\numask 077\n{self.own}\n{script}"
        return super().sh(f"{self.guard}\nnsenter --mount={self.target} -- bash -s <<'__PRIVATE_CASE__'\n"
                          f"{nested}\n__PRIVATE_CASE__")

    def sync(self,local,remote,*,down=False,extra=()):
        self.sh("true")
        program=f"nsenter --mount={self.target} -- rsync"
        return super().sync(local,remote,down=down,extra=["--rsync-path="+program,*extra])

    def submit(self,rev,key,gpu,argv,**meta):
        require(not (self.local/"control/receipts"/(key+".json")).exists(),"job already assigned")
        return super().submit(rev,key,gpu,argv,execution_storage="leased working memory",**meta)
