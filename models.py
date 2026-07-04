"""
models.py
=========
Core domain data structures for the Coalition Search-and-Rescue POC.

These map directly onto concepts from Bradshaw et al., "Intelligent Agents
for Coalition Search and Rescue Task Support" (AAAI-04):

- IncaTask        -> the paper's I-N-C-A task representation used by I-X
                     (Issues, Nodes/activities, Constraints, Annotations)
                     for building a shared, human-readable rescue plan.
- Policy          -> a KAoS-style authorization/obligation policy that
                     governs what a coalition agent is permitted to do
                     (e.g. "Gaoan military aircraft may not enter Arabello
                     sovereign airspace without clearance").
- Resource        -> a candidate rescue asset (helicopter, boat, etc.)
                     advertised with a DAML-S/OWL-S-like capability
                     profile that a matchmaker agent can reason over.
- Hospital        -> a medical facility advertised with treatment
                     capabilities, used by the Hospital Information Agent.
- Incident        -> the downed-airman / casualty report that kicks off
                     the whole coordination process.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import math


class Nation(str, Enum):
    US = "United States"
    GAOAN = "Gaoan"
    ARABELLO = "Arabello"
    NEUTRAL = "Neutral / Civilian"


class ResourceType(str, Enum):
    HELICOPTER = "helicopter"
    PATROL_BOAT = "patrol_boat"
    FIXED_WING = "fixed_wing"


@dataclass
class LatLon:
    lat: float
    lon: float

    def distance_km(self, other: "LatLon") -> float:
        """Simple haversine distance, good enough for a POC map."""
        r = 6371.0
        p1, p2 = math.radians(self.lat), math.radians(other.lat)
        dphi = math.radians(other.lat - self.lat)
        dlambda = math.radians(other.lon - self.lon)
        a = (math.sin(dphi / 2) ** 2
             + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2)
        return 2 * r * math.asin(math.sqrt(a))


@dataclass
class Resource:
    """A candidate SAR asset advertised on the coalition 'grid'.

    `capabilities` plays the role of the paper's DAML-S/OWL-S semantic
    service profile: a matchmaker agent compares these against the
    requirements attached to the I-N-C-A task rather than relying on
    hand-coded, resource-specific logic.
    """
    id: str
    name: str
    nation: Nation
    rtype: ResourceType
    location: LatLon
    speed_kmh: float
    capabilities: List[str]           # e.g. ["winch", "medic", "night_vision"]
    status: str = "available"         # available | tasked | unavailable
    requires_airspace_clearance_in: List[Nation] = field(default_factory=list)

    def eta_minutes(self, target: LatLon) -> float:
        dist = self.location.distance_km(target)
        return round((dist / self.speed_kmh) * 60, 1)


@dataclass
class Hospital:
    id: str
    name: str
    nation: Nation
    location: LatLon
    capabilities: List[str]           # e.g. ["burn_unit", "trauma_center", "icu"]
    bed_availability: int


@dataclass
class Incident:
    id: str
    callsign: str
    location: LatLon
    location_nation: Nation           # sovereign airspace/territory of the incident
    injury: str                       # e.g. "burns"
    urgency: str                      # "routine" | "priority" | "critical"
    required_capabilities: List[str]  # required rescue-asset capabilities

    _URGENCY_WEIGHT = {"critical": 3, "priority": 2, "routine": 1}

    def priority_score(self) -> int:
        """Simple triage priority used by the ContentionResolverAgent when
        two or more incidents compete for the same scarce resource. A real
        system would fold in more than urgency (survivability curve, time
        since last contact, etc.) -- this is intentionally simple so the
        negotiation logic stays easy to explain."""
        return self._URGENCY_WEIGHT.get(self.urgency, 1)


class PolicyEffect(str, Enum):
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    ALLOW = "allow"


@dataclass
class Policy:
    """A KAoS-style coalition policy.

    In the real CoSAR-TS system these are represented in OWL and enforced
    by distributed KAoS guards; here we encode the same idea as a simple
    predicate + effect so the reasoning is transparent and easy to explain
    in an interview.
    """
    id: str
    description: str
    applies_to_nation: Nation
    restricted_in_territory: Nation
    effect: PolicyEffect

    def violated_by(self, resource: Resource, incident: Incident) -> bool:
        return (
            resource.nation == self.applies_to_nation
            and incident.location_nation == self.restricted_in_territory
        )


# ---------------------------------------------------------------------------
# I-N-C-A task representation (Issues, Nodes, Constraints, Annotations)
# ---------------------------------------------------------------------------

@dataclass
class Issue:
    text: str
    resolved: bool = False
    resolution: Optional[str] = None


@dataclass
class ActivityNode:
    name: str
    status: str = "pending"     # pending | in_progress | done | blocked
    assigned_to: Optional[str] = None
    detail: Optional[str] = None


@dataclass
class Constraint:
    text: str
    satisfied: Optional[bool] = None


@dataclass
class Annotation:
    author: str
    text: str


@dataclass
class IncaTask:
    """Shared, human-and-agent-readable plan object (the paper's I-X
    'issue/node/constraint/annotation' plan), used as the coordination
    artifact that every agent reads from and writes to."""
    title: str
    issues: List[Issue] = field(default_factory=list)
    nodes: List[ActivityNode] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)
    annotations: List[Annotation] = field(default_factory=list)

    def add_annotation(self, author: str, text: str):
        self.annotations.append(Annotation(author=author, text=text))
