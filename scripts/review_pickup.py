"""Rehearse a preference change across a signed group purchase in the same synthetic vault.

Use the HumanAI Coordination 0.13.0 agent lab and its shop environment with Twin 0.28.0.
The script verifies the published archive before loading its simulated households and shop.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from review_forest import CONTEXT, CUE, FIRST, StudyClock, prepare, rehearse

from aitwin import intentions, preference_review
from aitwin.journey import export
from aitwin.vault import Vault
from aitwin.workflow import LiveTwin

LAB_SHA256 = "21d716c8f32619c030aab527b157f936e081d4d975df6845eb042bee64a31707"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Household:
    def prepare(self, home, job):
        from verify_pickup import _VAULT_PASSPHRASE

        self.path = home / "inventory.vault"
        self.reminder = job[job.index("--reminder") + 1]
        self.folder = home / "private-forest"
        self.folder.mkdir()
        with (
            Vault.open(self.path, _VAULT_PASSPHRASE) as vault,
            patch("aitwin.preferences.datetime", StudyClock),
            patch("aitwin.vault._knowledge_now", lambda: StudyClock.current),
            patch.object(StudyClock, "current", FIRST),
        ):
            self.later = prepare(vault, self.folder, FIRST)
            self.clock = StudyClock.current
            review = preference_review.preview(vault, CONTEXT, "create")
            self.prior = {r["id"] for r in vault.records()}
            self.token = review["confirmation"]
            require(
                self.token and self.reminder in self.prior, "The two activities must coexist."
            )
            live = LiveTwin(vault)
            brief = live.current().assist(CUE, CONTEXT, limit=1, require_guide=True)
            export(live, brief, self.folder / "before.png", seed=23, size=512)

    def finish(self, home, outcome, observed, public):
        from humanai_coordination import outcomes
        from verify_pickup import _VAULT_PASSPHRASE

        require(home / "inventory.vault" == self.path, "Wrong household.")
        with (
            Vault.open(self.path, _VAULT_PASSPHRASE) as vault,
            patch("aitwin.preferences.datetime", StudyClock),
            patch.object(StudyClock, "current", self.clock),
        ):
            records = {r["id"] for r in vault.records()}
            require(self.prior < records and len(records - self.prior) == 1, "Unexpected edits.")
            receipt_id = (records - self.prior).pop()
            receipt = vault.get(receipt_id)
            require(
                outcomes.read(receipt, now=observed.timestamp()) == outcome, "Receipt mismatch."
            )
            markers = [
                *records,
                CONTEXT,
                CUE,
                self.token,
                "footbridge",
                "birch trees",
                "blue shadows",
            ]
            require(
                not any(m.encode() in message for m in markers for message in public),
                "A checked private value reached the exchange.",
            )
            try:
                preference_review.apply(vault, CONTEXT, "create", self.token)
            except ValueError as error:
                require("review changed" in str(error), "Unexpected cause of refusal.")
            else:
                raise AssertionError("The receipt must invalidate a pending confirmation.")

            # Hold the feedback clock constant to separate a stock update from choice decay.
            result = rehearse(vault, self.later, self.folder)
            require(
                result["sha256"]["current"]
                == hashlib.sha256((self.folder / "before.png").read_bytes()).hexdigest(),
                "A stock update changed the generated pixels.",
            )
            require(vault.get(receipt_id) == receipt, "The preference reset changed the receipt.")
            intentions.finish(vault, self.reminder, revision=vault.revision())
            for purpose in ("recall", "create"):
                ranking = (
                    LiveTwin(vault)
                    .current()
                    .assist(receipt["description"], CONTEXT, purpose=purpose)
                )
                require(
                    (receipt_id in ranking["evidence_ids"]) == (purpose == "recall"),
                    "The receipt crossed its permission boundary.",
                )
            self.forest = result["predicted_and_observed_evidence"]


def run(archive):
    with TemporaryDirectory() as tmp, archive.open("rb") as source:
        require(
            hashlib.file_digest(source, "sha256").hexdigest() == LAB_SHA256,
            "Use the published HumanAI Coordination 0.13.0 agent-lab.zip.",
        )
        with ZipFile(source) as files:
            files.extractall(tmp)
        lab = Path(tmp) / "agent-lab"
        sys.path[:0] = [str(lab / "scripts"), str(lab / "shop")]
        from django.conf import settings
        from django.db import connections
        from oscar_relay import REFERENCE, verify

        owner = Household()
        root = Path(tmp) / "exercise"
        root.mkdir()
        try:
            shop = verify(root, lab, owner)
            require(shop == json.loads(REFERENCE.read_bytes()), "The shop outcome changed.")
        finally:
            if settings.configured:
                connections.close_all()
            del sys.path[:2]
        return {
            "protocol": "preference-review-pickup-v1",
            "synthetic": True,
            "single_account_loopback": True,
            "scripted_decisions": True,
            "payments": shop["payments"],
            "household_units": shop["scripted_received_units"],
            "household_savings_pence": shop["household_net_vs_30p_pence"],
            "shop_gain_pence": shop["shop_gain_vs_outside_option_pence"],
            "reference_shop_outcome_preserved": True,
            "checked_private_markers_found": False,
            "receipt_invalidated_pending_confirmation": True,
            "receipt_preserved_current_pixels_at_fixed_feedback_time": True,
            "new_preview_matched_outcome": owner.forest,
            "undo_recovered_current_pixels": True,
            "receipt_unchanged_and_recall_only": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="path to the original agent-lab.zip")
    print(json.dumps(run(parser.parse_args().archive), indent=2))
