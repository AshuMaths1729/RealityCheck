# Reality Check: start here

Build a policy that uses cameras to control a robot arm. Test it in simulation; the top three eligible
teams take their best submission to the real-arm final.

## Resources

| Resource | What it is | Link |
|---|---|---|
| Reality Check dataset | 93 episodes on the real UR12e cell (human demonstrations and some policy rollouts); wrist/left/right 640×360, 20 Hz, LeRobot v3. MIT | [Hugging Face](https://huggingface.co/datasets/w3joe/reality-check-dataset); [details](contestants/RULES.md#data-parts-and-models) |
| Practice simulator | Both public tasks, all four rooms incl. the scanned real cell; generate your own sim data | [`contestants/PRACTICE.md`](contestants/PRACTICE.md) |
| SimReady Hardware (Kaedim / Project Sim) | Source meshes of the simulator's parts and rooms. CC-BY-4.0 | [Hugging Face](https://huggingface.co/datasets/projectsim/simready-hardware) |
| Starter template | `Policy` class, server examples, `rc_sdk`, selftest | [`starter/`](starter/) |
| SmolVLA (LeRobot) | A small VLA, with a ready example for this API | [`starter/examples/smolvla/`](starter/examples/smolvla/); [Hugging Face](https://huggingface.co/lerobot/smolvla_base) |
| FLUX 3 Action (Black Forest Labs) | An action model; runs on the judged RTX PRO 6000 in the v13 image (KSI-030) | [GitHub](https://github.com/black-forest-labs/flux-action); [`contestants/KNOWN-ISSUES.md`](contestants/KNOWN-ISSUES.md) |
| Judged policy image | What's installed: the RTX PRO 6000 image and its lock files | [`runtime/release.json`](runtime/release.json), [`runtime/locks/`](runtime/locks/), [`contestants/KNOWN-ISSUES.md`](contestants/KNOWN-ISSUES.md) |
| Sample observations | One real-format observation for offline testing | [`starter/scripts/sample_obs/`](starter/scripts/sample_obs/) |
| Sponsor resources | Sponsor tools, credits and offers | [AI Engine Exchange](https://aiengine.exchange) |
| Questions and bugs | Issues on the pack repo | [GitHub issues](https://github.com/lucasucal/reality-check-contestants/issues) |

## Your next steps

1. **Make a team.** Form a team of three or four, including the lead, in [EngineExchange](https://www.aiengine.exchange/).
   Everyone must be approved and checked in before the team submits.
2. **Start building.** Copy [`starter/`](starter/) to your own repository. It includes an example
   policy and a self-test.
3. **Try it out.** Follow the [practice guide](contestants/PRACTICE.md) to run your policy
   on the public tasks.
4. **Submit.** Follow the [submission guide](contestants/SUBMIT.md) and submit on
   EngineExchange: a public GitHub repository for your Python code and your own public, ungated
   Hugging Face repository for your model weights.

Judging runs your policy in the published image with no internet access. Use the packages already in
the image or permissible pure-Python code included in your repository; dependencies are not installed
from your repository. Put all model files in your Hugging Face repository and load them from `/weights`.
See [the image package list](contestants/KNOWN-ISSUES.md#packages) and the
[submission guide](contestants/SUBMIT.md#import-paths-working-directory-and-the-sandbox).

## The public tasks

- **Bolt to tray:** place a bolt or a washer in the tray. These are variations of the same task.
- **Bolt and nut to fixture:** put the smaller bolt and the nut into their matching places.

## Where to find details

Read in this order: [event at a glance](contestants/README.md), [rules, scoring and limits](contestants/RULES.md),
[safety limits](contestants/SAFETY.md), [policy API](docs/api.md), [practice and local setup](contestants/PRACTICE.md),
[submission, weights and errors](contestants/SUBMIT.md), [image packages and known issues](contestants/KNOWN-ISSUES.md).

If you use a coding agent, point it at [`AGENTS.md`](AGENTS.md).
