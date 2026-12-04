"""Repair instructions shared by the offline pilot and the training hook."""

INSTRUCTION = """Your page was loaded in a browser and tested against the requested behaviour. Test report:

{feedback}

Fix the problems by editing your code. Reply only with edit blocks in exactly this format, one block per change:

<<<<<<< SEARCH
lines copied exactly from your code
=======
replacement lines
>>>>>>> REPLACE

Each SEARCH part must match your code exactly and be unique. Change only what is needed; do not rewrite the whole file."""

INSTRUCTION_V2 = INSTRUCTION + """
Keep every SEARCH part short: at most 12 lines, starting at the line that must change."""
