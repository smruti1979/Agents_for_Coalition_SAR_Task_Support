"""
data.py
=======
Default scenario data, modeled closely on the "Binni" coalition peacekeeping
example used throughout Bradshaw et al. (AAAI-04): a downed pilot near the
coastal border of two fictitious coalition-partner nations, Gaoan and
Arabello, with US forces also participating in the coalition.

This is deliberately editable from the Streamlit sidebar so the demo can
show *why* the agents reach different conclusions when the scenario changes
(different injury, different incident location, policies toggled on/off).
"""

from models import (
    Nation, ResourceType, LatLon, Resource, Hospital, Incident, Policy,
    PolicyEffect,
)

# Rough fictitious coastline geography, purely for a clean demo map.
GAOAN_BASE = LatLon(12.10, 45.00)
ARABELLO_BASE = LatLon(11.40, 45.90)
US_SHIP = LatLon(11.95, 46.30)
INCIDENT_SITE = LatLon(11.70, 45.55)   # inside Arabello territorial waters/airspace
INCIDENT_SITE_2 = LatLon(11.65, 45.62)  # second casualty, same general area

HOSPITAL_GAOAN_CITY = LatLon(12.05, 44.95)
HOSPITAL_ARABELLO_CITY = LatLon(11.35, 45.95)
HOSPITAL_US_FIELD = LatLon(11.90, 46.25)


def default_resources():
    return [
        Resource(
            id="R1",
            name="USS Reliant SH-60 'Rescue 1'",
            nation=Nation.US,
            rtype=ResourceType.HELICOPTER,
            location=US_SHIP,
            speed_kmh=260,
            capabilities=["winch", "medic", "night_vision", "over_water_rescue"],
            requires_airspace_clearance_in=[Nation.ARABELLO],
        ),
        Resource(
            id="R2",
            name="Gaoan Army Mi-17 'Falcon 2'",
            nation=Nation.GAOAN,
            rtype=ResourceType.HELICOPTER,
            location=GAOAN_BASE,
            speed_kmh=230,
            capabilities=["winch", "medic"],
            requires_airspace_clearance_in=[Nation.ARABELLO],
        ),
        Resource(
            id="R3",
            name="Arabello Coast Guard Cutter 'Vigilant'",
            nation=Nation.ARABELLO,
            rtype=ResourceType.PATROL_BOAT,
            location=ARABELLO_BASE,
            speed_kmh=45,
            capabilities=["medic", "over_water_rescue"],
            requires_airspace_clearance_in=[],
        ),
    ]


def default_hospitals():
    return [
        Hospital(
            id="H1",
            name="Gaoan National Medical Center",
            nation=Nation.GAOAN,
            location=HOSPITAL_GAOAN_CITY,
            capabilities=["trauma_center", "icu"],
            bed_availability=4,
        ),
        Hospital(
            id="H2",
            name="Arabello Regional Hospital (Burn Unit)",
            nation=Nation.ARABELLO,
            location=HOSPITAL_ARABELLO_CITY,
            capabilities=["burn_unit", "trauma_center", "icu"],
            bed_availability=2,
        ),
        Hospital(
            id="H3",
            name="US Fleet Field Hospital",
            nation=Nation.US,
            location=HOSPITAL_US_FIELD,
            capabilities=["trauma_center"],
            bed_availability=6,
        ),
    ]


def default_policies():
    return [
        Policy(
            id="P1",
            description=(
                "Gaoan military aircraft shall not enter Arabello sovereign "
                "airspace without prior diplomatic clearance."
            ),
            applies_to_nation=Nation.GAOAN,
            restricted_in_territory=Nation.ARABELLO,
            effect=PolicyEffect.DENY,
        ),
        Policy(
            id="P2",
            description=(
                "US coalition aircraft require standing coalition clearance "
                "(pre-approved) to enter Arabello airspace for SAR missions."
            ),
            applies_to_nation=Nation.US,
            restricted_in_territory=Nation.ARABELLO,
            effect=PolicyEffect.ALLOW,
        ),
    ]


def default_incident():
    return Incident(
        id="INC-1",
        callsign="Cutlass 34",
        location=INCIDENT_SITE,
        location_nation=Nation.ARABELLO,
        injury="burns",
        urgency="critical",
        required_capabilities=["medic", "over_water_rescue"],
    )


def default_incident_2():
    """A second, simultaneous casualty near the same coastline, used for
    the multi-casualty contention scenario. With required capabilities of
    ['medic', 'winch'] for both incidents, the Gaoan helicopter is
    capability-eligible but policy-denied in Arabello territory, and the
    patrol boat lacks a winch -- leaving a single genuinely viable
    helicopter (the US SH-60) that both casualties need at once. That's
    the deliberate setup for negotiation/contention to be visible."""
    return Incident(
        id="INC-2",
        callsign="Nighthawk 7",
        location=INCIDENT_SITE_2,
        location_nation=Nation.ARABELLO,
        injury="trauma",
        urgency="priority",
        required_capabilities=["medic", "winch"],
    )


def default_multi_incident_scenario():
    """Two simultaneous incidents contending for the same scarce coalition
    helicopter -- the multi-casualty negotiation demo."""
    inc1 = default_incident()
    inc1.required_capabilities = ["medic", "winch"]
    inc2 = default_incident_2()
    return [inc1, inc2]
