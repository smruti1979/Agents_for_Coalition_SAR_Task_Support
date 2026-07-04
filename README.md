# CoSAR-TS: Coalition Search & Rescue Multi-Agent POC

A runnable reconstruction of the multi-agent architecture from:

> Bradshaw, J. M., Feltovich, P., Johnson, M., Bunch, L., Breedy, M., Eskridge,
> T., Jung, H., Lott, J., and Uszok, A. **"Intelligent Agents for Coalition
> Search and Rescue Task Support."** AAAI-04.
> https://cdn.aaai.org/AAAI/2004/AAAI04-167.pdf

The paper describes **CoSAR-TS**, a 2004-era system built on I-X (shared
task representation), KAoS (policy-governed agent behavior), and semantic
web service matchmaking, applied to a coalition search-and-rescue scenario
("Binni"): a downed pilot near the border of two fictitious allied nations,
where the fastest available rescue helicopter turns out to be barred from
the incident's airspace by coalition policy.

This POC reimplements the same *ideas* — capability-based matchmaking,
declarative policy enforcement, explainable multi-agent decision-making,
human-in-the-loop escalation — as a small, clean, modern Python codebase
you can run, read, and extend in an afternoon.

## "Multi-agent" without any LLMs — why that's still accurate

This project uses **zero LLMs**, and that's a deliberate choice, not a gap.
"Multi-agent system" (MAS) is a decades-old term from distributed AI — the
paper this POC is based on (AAAI-04) is itself a classical, non-LLM
multi-agent systems paper, built on KAoS and I-X, both of which pre-date
LLMs by years. What defines a system as multi-agent is its *architecture*,
not its underlying reasoning technology:

- **Distinct, autonomous decision-makers.** Each agent
  (`ResourceMatchmakerAgent`, `PolicyAgent`, `HospitalInfoAgent`,
  `CasualtyAdvocateAgent`, `ContentionResolverAgent`) owns a separate
  responsibility and reasons independently over its own slice of the
  problem — none of them has full knowledge or control of the outcome.
- **Message-passing coordination, not shared state.** Agents communicate
  via `MessageBus` rather than calling into each other's internals or
  sharing memory — the same idea as the paper's CoABS Grid, or a classic
  FIPA-ACL message bus.
- **Negotiation over contested resources.** The multi-casualty scenario
  implements the textbook definition of MAS coordination — the Contract
  Net Protocol (Smith, 1980), which is 40+ years older than any LLM.
  Independent `CasualtyAdvocateAgent`s bid, and a `ContentionResolverAgent`
  arbitrates; neither has visibility into the other's internal state.
- **Emergent outcomes no single agent could produce alone.** The fastest
  rescue asset gets vetoed by policy; the higher-priority casualty wins a
  contested resource over a lower-priority one — these outcomes come from
  agent *interaction*, not from one centralized function.

If asked "where's the AI, then?" — the intelligence here is classical
symbolic AI: capability matchmaking, declarative policy reasoning, and
priority-based negotiation/allocation. That's a legitimate, still
widely-used branch of AI, and it's exactly what the cited paper is about.
It's also a deliberate design choice for *auditability*: every decision
is logged with its reasoning (see below), which was the original paper's
own motivation — coalition operators needed to verify machine reasoning,
not just receive a black-box answer.

None of this rules out LLMs — see "Natural next steps" below for exactly
where an LLM-based planner would slot into this architecture as a
generalization of the current fixed pipeline, without changing what makes
the system multi-agent in the first place.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## What it does

There are two scenarios, switchable from the sidebar.

### Scenario 1: Single Incident

1. You configure an incident in the sidebar (injury type, urgency, which
   nation's territory it occurs in, required rescue capabilities).
2. Click **Run Coordination**. Five agents execute in sequence, each
   posting messages to a shared log:
   - **ResourceMatchmakerAgent** — matches available assets' advertised
     capability profiles against the task's required capabilities and
     ranks them by ETA (this is the semantic-matchmaking piece from the
     paper, simplified from DAML-S/OWL-S profile matching to plain
     capability-list matching, but structurally the same idea).
   - **PolicyAgent** — a small KAoS-style rule engine. Declarative
     `Policy` objects say things like *"Gaoan aircraft may not enter
     Arabello airspace without clearance"* and get applied per-candidate,
     independently of capability matching, so you can see policy
     **exclude the fastest asset** even though it's otherwise the best fit
     — exactly the scenario the original paper highlights.
   - **HospitalInfoAgent** — matches the casualty's injury to hospital
     treatment capability (e.g. burns → burn unit) and picks the nearest
     qualifying facility with an open bed.
   - **NotificationAgent** — simulates dispatch notifications to the
     tasked asset and receiving hospital.
   - **CoordinatorAgent** — orchestrates the above and builds a shared,
     human-readable **I-N-C-A plan** (Issues / Nodes / Constraints /
     Annotations), the same plan structure the I-X toolkit in the original
     paper used so humans and agents could collaborate on one artifact.
3. You get four views: the live agent conversation, a map of the
   scenario, the structured I-N-C-A plan, and a final decision panel that
   explains *why* each candidate was accepted, denied, or escalated for
   human approval.

### Scenario 2: Multi-Casualty Contention (negotiation)

Two casualties go down simultaneously near the same coastline, both
requiring `medic` + `winch`. By construction there's only **one** coalition
helicopter that's both capability-eligible and policy-cleared to reach
either of them (the patrol boat has no winch; the Gaoan helicopter is
policy-denied in Arabello territory) — so the two casualties genuinely
contend for the same scarce asset. This adds a negotiation layer on top of
the Scenario 1 pipeline, loosely modeled on the **Contract Net Protocol**
(Smith, 1980), a classic multi-agent-systems coordination pattern that
sits naturally alongside the paper's own architecture:

- **CasualtyAdvocateAgent** (one per casualty) — reuses the same
  matchmaker and policy agents to discover *its own* incident's eligible
  resources, and submits them as a ranked bid.
- **ContentionResolverAgent** — detects when bids overlap on the same
  resource, orders the incidents by triage priority (urgency-weighted),
  and runs a single-round greedy allocation: the highest-priority casualty
  gets its top eligible choice; the next casualty falls back to its
  best *remaining* option; anyone left with nothing is explicitly flagged
  as **unresolved / escalate to coalition mutual aid**, never silently
  dropped.
- **MultiIncidentCoordinatorAgent** — runs the bidding round, the
  negotiation, then routes each resolved casualty through hospital
  selection (with simple bed-count contention — a hospital's beds are
  decremented as casualties are routed to it, so a second casualty
  needing the same facility can be pushed to its next-best option) and
  notification, building one combined I-N-C-A plan covering both
  casualties.

In the default setup, the **critical** casualty wins the contested
helicopter and the **priority** casualty is explicitly escalated for
mutual aid — you can flip both casualties' urgency levels in the sidebar
and re-run to see the negotiation outcome change, including a tie-break
case if both are set to the same urgency.

Four views: the live negotiation log (bids + award/escalation decisions),
a bids-and-allocation table, the scenario map, and the combined I-N-C-A
plan spanning both casualties.

## Architecture

```
data.py     -> scenario data (resources, hospitals, policies, incident(s))
models.py   -> domain types, I-N-C-A plan representation, triage priority
agents.py   -> single-incident agents + negotiation agents + MessageBus
app.py      -> Streamlit UI, both scenarios
```

Agents at a glance:

| Agent | Role |
|---|---|
| `ResourceMatchmakerAgent` | Capability-based matchmaking (semantic matchmaking analog) |
| `PolicyAgent` | KAoS-style declarative policy enforcement |
| `HospitalInfoAgent` | Capability + distance based hospital selection |
| `NotificationAgent` | Simulated dispatch notifications |
| `CoordinatorAgent` | Single-incident orchestration + I-N-C-A plan |
| `CasualtyAdvocateAgent` | Per-casualty bidding agent (multi-incident scenario) |
| `ContentionResolverAgent` | Contract-Net-style priority negotiation over contested resources |
| `MultiIncidentCoordinatorAgent` | Multi-incident orchestration + combined I-N-C-A plan |

Design choices worth calling out in an interview:

- **Separation of capability reasoning from authorization reasoning.**
  The matchmaker never looks at policy, and the policy agent never
  re-evaluates capability. This mirrors the paper's architecture and is
  good practice generally: it keeps each agent's logic simple, testable,
  and independently explainable.
- **Policies are data, not code.** Adding a new coalition rule means
  adding a `Policy(...)` object, not touching agent logic — the same
  motivation behind KAoS's use of OWL-encoded policies in the original
  system.
- **Adjustable autonomy.** A policy can `DENY`, `ALLOW`, or
  `REQUIRE_APPROVAL`. The last one doesn't block the pipeline outright —
  it surfaces as an open `Issue` in the shared plan and a UI affordance
  for a human to approve, which is the paper's core "human-agent
  teamwork" idea in miniature.
- **Everything is explainable by construction.** Every agent decision is
  logged with *why* (which policy fired, which capability matched, which
  distance/ETA won), because the paper's central thesis is that coalition
  operators need to trust and audit agent recommendations, not just
  receive an answer.

## How this differs from the 2004 system (be upfront about this)

This is a **POC that demonstrates the architectural pattern**, not a
reimplementation of CoSAR-TS's actual infrastructure:

- No real CoABS Grid / JADE-style agent transport — `MessageBus` is an
  in-process log standing in for it.
- No OWL/DAML-S ontologies or a real KAoS policy service — policies and
  capabilities are plain Python objects/lists, chosen so the reasoning is
  transparent and easy to extend, at the cost of real semantic
  interoperability.
- No real I-X planner (I-Plan) — the `IncaTask` structure captures the
  paper's I-N-C-A representation, but plan construction here is a fixed
  pipeline, not general-purpose HTN/mixed-initiative planning.

## Natural next steps (good talking points for "how would you extend this")

- Swap the in-process `MessageBus` for real agent processes talking over
  HTTP/gRPC or a message broker (Redis/RabbitMQ/Kafka), closer to CoABS.
- Replace the capability-list matching with real OWL/RDF ontologies and
  SPARQL-based matchmaking (rdflib), closer to DAML-S/OWL-S profiles.
- Replace the flat `Policy` list with a real policy engine (e.g. Open
  Policy Agent / Rego), which is the modern-day analog of KAoS.
- Generalize the coordinator agents into an actual planner (e.g. an HTN
  planner or an LLM-based planning agent) that can compose the pipeline
  dynamically instead of following a fixed sequence.
- Extend `ContentionResolverAgent` beyond a single greedy round into a full
  multi-round Contract Net Protocol (announce → bid → award → re-announce
  unresolved tasks), or into a proper combinatorial/auction-based allocator
  when there are many incidents and many resources at once.
- Model resource *reassignment*: currently an awarded resource stays
  committed even if a higher-priority casualty appears mid-mission; a
  fuller system would let the resolver interrupt/redirect an in-flight
  asset under the right policy conditions.
- Feed the negotiation outcome back to the losing casualty's advocate as a
  concrete mutual-aid request to a neighboring coalition/agency, rather
  than just flagging it as unresolved.
