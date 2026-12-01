'''
One descriptor match (section 7): nearest and second-nearest database rows, the distance ratio and the decision.
'''
from dataclasses import dataclass
from typing import Optional


@dataclass
class Match:
    query: int  # row in the query descriptors
    nearest: int  # database row of the nearest neighbour
    second: int  # database row of the second neighbour, -1 if there is none
    d1: float  # Euclidean distance to the nearest
    d2: float  # Euclidean distance to the second (inf if there is none)
    ratio: float  # d1 / d2 (nan when d2 = 0)
    accepted: bool  # passes the distance-ratio test
    method: str  # "exact" or "bbf"
    checked: Optional[int] = None  # BBF only: database points checked
