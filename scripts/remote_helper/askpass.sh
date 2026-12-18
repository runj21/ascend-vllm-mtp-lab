#!/bin/bash
# Non-interactive SSH password prompt. Set SSH_TARGET_PASS in env.
printf '%s\n' "${SSH_TARGET_PASS:?set SSH_TARGET_PASS}"
