"""Bounded numeric packets between two jobs joined by the caller's authenticated SSH clients."""
import os
import select
import socket
import subprocess



class Channel:
    def __init__(self,reader=3,writer=4,timeout=1200):
        self.reader,self.writer,self.timeout = reader,writer,timeout

    def recv(self,count):
        if not select.select([self.reader],[],[],self.timeout)[0]:
            raise TimeoutError("inference input timeout")
        return os.read(self.reader,count)

    def sendall(self,packet):
        data = memoryview(packet)
        while data:
            if not select.select([],[self.writer],[],self.timeout)[1]:
                raise TimeoutError("inference output timeout")
            n = os.write(self.writer,data[:32768])
            if n<1:
                raise EOFError("short write")
            data = data[n:]


def joined(first,second):
    """Join the two standard streams without opening a network port or logging observations."""
    a,b = socket.socketpair()
    with a,b:
        one = subprocess.Popen(first,stdin=a,stdout=a)
        a.close()
        try:
            two = subprocess.Popen(second,stdin=b,stdout=b)
            b.close()
            try:
                rc = two.wait()
                if rc:
                    raise RuntimeError(f"simulation client failed {rc}")
                if one.wait(timeout=150):
                    raise RuntimeError("model worker failed")
            finally:
                if two.poll() is None:
                    two.terminate()
                    two.wait(timeout=20)
        finally:
            if one.poll() is None:
                one.terminate()
                one.wait(timeout=20)


if __name__=="__main__":
    import sys
    i = sys.argv.index("--peer")
    if sys.argv[1]!="ssh" or sys.argv[i+1]!="ssh":
        raise ValueError("expected two SSH clients")
    joined(sys.argv[1:i],sys.argv[i+1:])
