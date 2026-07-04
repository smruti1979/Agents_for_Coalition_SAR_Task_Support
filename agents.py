"""
agents.py
=========
Agent implementations for the Coalition Search-and-Rescue (CoSAR-TS) POC.

Each class below is a small, independent reasoner with a single
responsibility, modeled on a specific role from Bradshaw et al. (AAAI-04).
They don't share global state directly -- they communicate by passing
messages onto a `MessageBus` and by reading/writing the shared `IncaTask`
plan object, echoing the paper's use of the CoABS Grid for agent
communication and I-X for shared plan state.

Agent                        Paper role
---------------------------  ------------------------------------------------
CoordinatorAgent              Human-assistant "SAR Task Coordination" agent
                               that owns the I-N-C-A plan and drives the
                               overall workflow.
ResourceMatchmakerAgent       Semantic matchmaker: matches advertised asset
                               capability profiles against task requirements.
PolicyAgent                   KAoS policy-enforcement agent: filters/vetoes
                               candidate actions that violate coalition
                               policy (e.g. sovereignty / airspace rules).
HospitalInfoAgent             Hospital information agent: queries medical
                               facility capability + distance for casualty
                               care.
NotificationAgent             Sends (simulated) notifications to the
                               selected asset and receiving hospital.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import Counter

from models import (
    Resource, Hospital, Incident, Policy, PolicyEffect,
    IncaTask, Issue, ActivityNode, Constraint,
)


@dataclass
class Message:
    sender: str
    text: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    kind: str = "info"   # info | question | decision | warning | notify


class MessageBus:
    """Minimal pub/sub log standing in for the paper's CoABS Grid transport."""

    def __init__(self):
        self.messages: List[Message] = []

    def post(self, sender: str, text: str, kind: str = "info"):
        msg = Message(sender=sender, text=text, kind=kind)
        self.messages.append(msg)
        return msg


class ResourceMatchmakerAgent:
    """Semantic-matchmaking analog (DAML-S/OWL-S profile matching in the
    paper). Ranks resources by capability match and ETA, independent of
    policy -- policy is applied afterwards by the PolicyAgent, mirroring
    the paper's separation of *capability* reasoning from *authorization*
    reasoning."""

    name = "ResourceMatchmakerAgent"

    def __init__(self, bus: MessageBus):
        self.bus = bus

    def find_candidates(self, resources: List[Resource], incident: Incident) -> List[Resource]:
        self.bus.post(
            self.name,
            f"Querying coalition asset registry for capabilities "
            f"{incident.required_capabilities} near {incident.callsign}'s position...",
        )
        candidates = [
            r for r in resources
            if r.status == "available"
            and all(cap in r.capabilities for cap in incident.required_capabilities)
        ]
        if not candidates:
            self.bus.post(self.name, "No resources match required capabilities.", kind="warning")
            return []

        candidates.sort(key=lambda r: r.eta_minutes(incident.location))
        summary = ", ".join(f"{r.name} (ETA {r.eta_minutes(incident.location)} min)" for r in candidates)
        self.bus.post(self.name, f"Capability-matched candidates, ranked by ETA: {summary}")
        return candidates


class PolicyAgent:
    """KAoS-style policy enforcement. Filters candidate resources against
    coalition policies, and can also require a human-approval step rather
    than an outright allow/deny -- reflecting the paper's emphasis on
    *adjustable autonomy* (agents defer to a human when policy says so)."""

    name = "PolicyAgent"

    def __init__(self, bus: MessageBus, policies: List[Policy]):
        self.bus = bus
        self.policies = policies

    def evaluate(self, resources: List[Resource], incident: Incident):
        """Returns (allowed, needs_approval, denied) resource lists,
        each paired with the policy reason where relevant."""
        self.bus.post(
            self.name,
            f"Checking {len(resources)} candidate(s) against "
            f"{len(self.policies)} coalition polic{'y' if len(self.policies)==1 else 'ies'}...",
        )
        allowed, needs_approval, denied = [], [], []

        for r in resources:
            hit = None
            for p in self.policies:
                if p.violated_by(r, incident):
                    hit = p
                    break

            if hit is None:
                allowed.append((r, None))
                continue

            if hit.effect == PolicyEffect.DENY:
                denied.append((r, hit))
                self.bus.post(
                    self.name,
                    f"DENY: {r.name} may not be tasked -- policy {hit.id}: \"{hit.description}\"",
                    kind="warning",
                )
            elif hit.effect == PolicyEffect.REQUIRE_APPROVAL:
                needs_approval.append((r, hit))
                self.bus.post(
                    self.name,
                    f"APPROVAL REQUIRED for {r.name} -- policy {hit.id}: \"{hit.description}\"",
                    kind="warning",
                )
            else:  # ALLOW (explicit standing clearance)
                allowed.append((r, hit))
                self.bus.post(
                    self.name,
                    f"ALLOW: {r.name} covered by standing clearance -- policy {hit.id}.",
                )

        if allowed:
            self.bus.post(
                self.name,
                "Policy-cleared candidate(s): " + ", ".join(r.name for r, _ in allowed),
                kind="decision",
            )
        return allowed, needs_approval, denied


class HospitalInfoAgent:
    """Hospital Information Agent: matches casualty condition to facility
    capability, then ranks by distance from the incident (a proxy for the
    receiving-facility distance from the *rescue* resource in a full
    simulation)."""

    name = "HospitalInfoAgent"

    def __init__(self, bus: MessageBus):
        self.bus = bus

    def find_hospital(self, hospitals: List[Hospital], incident: Incident) -> Optional[Hospital]:
        required = self._capability_for_injury(incident.injury)
        self.bus.post(
            self.name,
            f"Querying hospital registry for '{incident.injury}' treatment capability "
            f"(requires: {required})...",
        )
        matches = [h for h in hospitals if required in h.capabilities and h.bed_availability > 0]
        if not matches:
            self.bus.post(self.name, "No hospital found with required capability and open beds.", kind="warning")
            return None

        matches.sort(key=lambda h: h.location.distance_km(incident.location))
        best = matches[0]
        self.bus.post(
            self.name,
            f"Selected {best.name} -- has '{required}', "
            f"{best.location.distance_km(incident.location):.0f} km away, "
            f"{best.bed_availability} bed(s) open.",
            kind="decision",
        )
        return best

    @staticmethod
    def _capability_for_injury(injury: str) -> str:
        mapping = {
            "burns": "burn_unit",
            "trauma": "trauma_center",
            "critical": "icu",
        }
        return mapping.get(injury, "trauma_center")


class NotificationAgent:
    name = "NotificationAgent"

    def __init__(self, bus: MessageBus):
        self.bus = bus

    def notify(self, resource: Optional[Resource], hospital: Optional[Hospital], incident: Incident):
        if resource:
            self.bus.post(
                self.name,
                f"NOTIFY -> {resource.name}: tasked for SAR of {incident.callsign} "
                f"at ({incident.location.lat:.2f}, {incident.location.lon:.2f}), "
                f"injury: {incident.injury}, urgency: {incident.urgency}.",
                kind="notify",
            )
        if hospital:
            self.bus.post(
                self.name,
                f"NOTIFY -> {hospital.name}: incoming casualty ({incident.injury}, "
                f"{incident.urgency}), prepare for arrival.",
                kind="notify",
            )


class CoordinatorAgent:
    """Owns the shared I-N-C-A plan and orchestrates the other agents,
    mirroring the paper's central task-coordination role: it doesn't do
    domain reasoning itself (that's delegated to specialists) but is
    responsible for sequencing, tracking issues/constraints, and producing
    a final, explainable plan."""

    name = "CoordinatorAgent"

    def __init__(self, bus: MessageBus, matchmaker: ResourceMatchmakerAgent,
                 policy_agent: PolicyAgent, hospital_agent: HospitalInfoAgent,
                 notifier: NotificationAgent):
        self.bus = bus
        self.matchmaker = matchmaker
        self.policy_agent = policy_agent
        self.hospital_agent = hospital_agent
        self.notifier = notifier

    def run(self, incident: Incident, resources: List[Resource], hospitals: List[Hospital]) -> IncaTask:
        task = IncaTask(title=f"SAR Task Plan -- {incident.callsign}")
        task.issues.append(Issue(text=f"Locate and recover {incident.callsign} ({incident.injury}, {incident.urgency})"))
        task.nodes.append(ActivityNode(name="Identify capable rescue asset", status="in_progress"))
        task.constraints.append(Constraint(text=f"Incident occurs in {incident.location_nation.value} territory"))

        self.bus.post(
            self.name,
            f"New incident received: {incident.callsign} down, injury='{incident.injury}', "
            f"urgency='{incident.urgency}', location in {incident.location_nation.value} territory. "
            f"Opening I-N-C-A task plan.",
        )

        # 1. Capability matchmaking (independent of policy)
        candidates = self.matchmaker.find_candidates(resources, incident)
        task.nodes[-1].detail = f"{len(candidates)} candidate(s) found by capability match"

        if not candidates:
            task.issues[-1].resolved = False
            task.nodes[-1].status = "blocked"
            self.bus.post(self.name, "No viable resource found -- task blocked.", kind="warning")
            return task, None, None, [], [], []

        # 2. Policy filtering
        task.nodes.append(ActivityNode(name="Apply coalition policy (KAoS-style authorization)", status="in_progress"))
        allowed, needs_approval, denied = self.policy_agent.evaluate(candidates, incident)

        for r, pol in denied:
            task.constraints.append(Constraint(
                text=f"{r.name} excluded -- violates policy {pol.id}", satisfied=False))
        for r, pol in needs_approval:
            task.issues.append(Issue(
                text=f"Human approval required to task {r.name} (policy {pol.id})", resolved=False))

        if not allowed:
            task.nodes[-1].status = "blocked"
            self.bus.post(
                self.name,
                "No policy-cleared resource available without further human approval.",
                kind="warning",
            )
            selected = None
        else:
            selected = allowed[0][0]
            task.nodes[-1].status = "done"
            task.nodes[-1].detail = f"Selected: {selected.name}"
            task.nodes.append(ActivityNode(
                name="Task selected asset", status="done", assigned_to=selected.name,
                detail=f"ETA {selected.eta_minutes(incident.location)} min",
            ))
            task.issues[0].resolved = True
            task.issues[0].resolution = f"Tasked {selected.name}"

        # 3. Hospital selection (runs in parallel with resource tasking in the real system)
        task.nodes.append(ActivityNode(name="Identify receiving medical facility", status="in_progress"))
        hospital = self.hospital_agent.find_hospital(hospitals, incident)
        if hospital:
            task.nodes[-1].status = "done"
            task.nodes[-1].detail = f"Selected: {hospital.name}"
        else:
            task.nodes[-1].status = "blocked"

        # 4. Notification
        if selected or hospital:
            task.nodes.append(ActivityNode(name="Notify tasked asset and receiving hospital", status="done"))
            self.notifier.notify(selected, hospital, incident)

        task.add_annotation(
            self.name,
            "Plan generated via capability matchmaking -> policy authorization -> "
            "medical routing -> notification, in that order, so that authorization "
            "constraints are always applied before an asset is actually tasked.",
        )
        return task, selected, hospital, allowed, needs_approval, denied


# ---------------------------------------------------------------------------
# Multi-casualty contention / negotiation extension
# ---------------------------------------------------------------------------
#
# The base pipeline above handles one incident at a time. Real coalition SAR
# operations routinely have *multiple* casualties competing for the same
# small pool of assets. The classes below add a negotiation layer, loosely
# modeled on the Contract Net Protocol (Smith, 1980) that the multi-agent
# systems literature the AAAI-04 paper sits within commonly builds on:
# each casualty gets an advocate agent that discovers its own eligible
# resources; a resolver agent then allocates contested resources by
# triage priority, with losers falling back to their next-best eligible
# option (or escalating for mutual aid if none remain).


class CasualtyAdvocateAgent:
    """Represents a single incident's interests during multi-incident
    resource contention. Discovers this incident's capability- and
    policy-eligible resources (reusing the same matchmaker/policy agents
    as the single-incident pipeline) and submits them as a ranked bid."""

    def __init__(self, bus: MessageBus, matchmaker: ResourceMatchmakerAgent,
                 policy_agent: PolicyAgent, incident: Incident):
        self.bus = bus
        self.matchmaker = matchmaker
        self.policy_agent = policy_agent
        self.incident = incident
        self.name = f"Advocate[{incident.callsign}]"

    def bid(self, resources: List[Resource]) -> List[Resource]:
        candidates = self.matchmaker.find_candidates(resources, self.incident)
        if not candidates:
            self.bus.post(self.name, f"No capability-eligible resource found for {self.incident.callsign}.", kind="warning")
            return []
        allowed, needs_approval, denied = self.policy_agent.evaluate(candidates, self.incident)
        eligible = [r for r, _ in allowed]
        if eligible:
            self.bus.post(
                self.name,
                f"Bidding for {self.incident.callsign} (priority={self.incident.priority_score()}, "
                f"urgency={self.incident.urgency}): ranked eligible resources = "
                + ", ".join(f"{r.name} (ETA {r.eta_minutes(self.incident.location)} min)" for r in eligible),
            )
        else:
            self.bus.post(self.name, f"No policy-cleared resource available to bid with for {self.incident.callsign}.", kind="warning")
        return eligible


class ContentionResolverAgent:
    """Resolves contention when two or more incidents' eligible-resource
    bids overlap. Runs a single-round, priority-ordered greedy allocation:
    the highest-priority (most urgent) incident gets first pick of its
    top-ranked eligible resource; the next incident picks its best
    *remaining* option, and so on. An incident left with no eligible
    resource is flagged for mutual-aid escalation rather than silently
    dropped -- consistent with the paper's emphasis on agents surfacing
    unresolved issues to a human rather than hiding failure."""

    name = "ContentionResolverAgent"

    def __init__(self, bus: MessageBus):
        self.bus = bus

    def allocate(self, bids: Dict[str, List[Resource]],
                 incidents_by_id: Dict[str, Incident]) -> Dict[str, Optional[Resource]]:
        counts = Counter(r.id for lst in bids.values() for r in lst)
        contested = sorted(rid for rid, c in counts.items() if c > 1)
        if contested:
            self.bus.post(
                self.name,
                f"Contention detected on resource(s): {', '.join(contested)} -- "
                f"running priority-based negotiation across {len(bids)} incident(s).",
                kind="warning",
            )
        else:
            self.bus.post(self.name, "No overlapping bids -- each incident has a distinct eligible resource.")

        order = sorted(bids.keys(), key=lambda iid: -incidents_by_id[iid].priority_score())
        ordering_desc = ", ".join(
            f"{incidents_by_id[i].callsign} (priority {incidents_by_id[i].priority_score()}, {incidents_by_id[i].urgency})"
            for i in order
        )
        self.bus.post(self.name, f"Negotiation order (highest triage priority first): {ordering_desc}")

        assigned: Dict[str, Optional[Resource]] = {}
        taken = set()
        for iid in order:
            incident = incidents_by_id[iid]
            choice = next((r for r in bids[iid] if r.id not in taken), None)
            if choice:
                taken.add(choice.id)
                assigned[iid] = choice
                was_contested = choice.id in contested
                note = " (won contested resource)" if was_contested else ""
                self.bus.post(
                    self.name,
                    f"AWARD: {choice.name} -> {incident.callsign}{note}, "
                    f"ETA {choice.eta_minutes(incident.location)} min.",
                    kind="decision",
                )
            else:
                assigned[iid] = None
                self.bus.post(
                    self.name,
                    f"UNRESOLVED: no eligible resource remains for {incident.callsign} "
                    f"(priority {incident.priority_score()}) -- escalating as a coalition "
                    f"mutual-aid request.",
                    kind="warning",
                )
        return assigned


class MultiIncidentCoordinatorAgent:
    """Coordinates multiple simultaneous incidents: gathers each casualty's
    resource bid via a CasualtyAdvocateAgent, resolves contention via
    ContentionResolverAgent, then routes each resolved incident through
    hospital selection and notification -- including simple bed contention
    (a hospital's bed count is decremented as incidents are routed to it,
    so a later incident can be pushed to its next-best hospital)."""

    name = "MultiIncidentCoordinatorAgent"

    def __init__(self, bus: MessageBus, matchmaker: ResourceMatchmakerAgent,
                 policy_agent: PolicyAgent, hospital_agent: HospitalInfoAgent,
                 notifier: NotificationAgent):
        self.bus = bus
        self.matchmaker = matchmaker
        self.policy_agent = policy_agent
        self.hospital_agent = hospital_agent
        self.notifier = notifier

    def run(self, incidents: List[Incident], resources: List[Resource], hospitals: List[Hospital]):
        task = IncaTask(title="SAR Task Plan -- Multi-Casualty Contention")
        self.bus.post(
            self.name,
            f"{len(incidents)} simultaneous incident(s) reported: "
            + ", ".join(f"{i.callsign} ({i.urgency}, {i.injury})" for i in incidents)
            + ". Opening shared I-N-C-A task plan and requesting bids from each casualty's advocate.",
        )
        for i in incidents:
            task.issues.append(Issue(text=f"Locate and recover {i.callsign} ({i.injury}, {i.urgency})"))
            task.constraints.append(Constraint(text=f"{i.callsign} incident occurs in {i.location_nation.value} territory"))

        # 1. Each incident's advocate bids for eligible resources.
        task.nodes.append(ActivityNode(name="Collect resource bids from casualty advocates", status="in_progress"))
        incidents_by_id = {i.id: i for i in incidents}
        bids: Dict[str, List[Resource]] = {}
        for incident in incidents:
            advocate = CasualtyAdvocateAgent(self.bus, self.matchmaker, self.policy_agent, incident)
            bids[incident.id] = advocate.bid(resources)
        task.nodes[-1].status = "done"

        # 2. Resolve contention.
        task.nodes.append(ActivityNode(name="Resolve resource contention (negotiation)", status="in_progress"))
        resolver = ContentionResolverAgent(self.bus)
        allocation = resolver.allocate(bids, incidents_by_id)
        task.nodes[-1].status = "done"

        # 3. Hospital routing per incident, with simple bed contention.
        task.nodes.append(ActivityNode(name="Route each casualty to a receiving hospital", status="in_progress"))
        remaining_hospitals = [
            Hospital(id=h.id, name=h.name, nation=h.nation, location=h.location,
                      capabilities=list(h.capabilities), bed_availability=h.bed_availability)
            for h in hospitals
        ]
        results = []
        for incident in incidents:
            resource = allocation.get(incident.id)
            hospital = self.hospital_agent.find_hospital(remaining_hospitals, incident)
            if hospital:
                for h in remaining_hospitals:
                    if h.id == hospital.id:
                        h.bed_availability -= 1
                        break
            self.notifier.notify(resource, hospital, incident)
            results.append({"incident": incident, "resource": resource, "hospital": hospital})

            node = ActivityNode(
                name=f"Outcome for {incident.callsign}",
                status="done" if resource else "blocked",
                assigned_to=resource.name if resource else None,
                detail=(f"Hospital: {hospital.name}" if hospital else "No hospital assigned"),
            )
            task.nodes.append(node)
            for iss in task.issues:
                if incident.callsign in iss.text:
                    iss.resolved = resource is not None
                    iss.resolution = f"Tasked {resource.name}" if resource else "Unresolved -- mutual aid requested"
        task.nodes[2].status = "done"

        task.add_annotation(
            self.name,
            "Negotiation resolves contested resources by triage priority (most urgent "
            "casualty picks first); an incident that loses every contested pick falls "
            "back to its next-best eligible resource, or is flagged for mutual aid if "
            "none remain. Hospital beds are decremented as incidents are routed, so a "
            "second incident needing the same hospital can be pushed to its next-best "
            "facility.",
        )
        return task, results, bids, allocation
