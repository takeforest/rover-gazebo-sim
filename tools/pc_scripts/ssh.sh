#!/bin/bash
# ローバーにSSHで入る
source ~/rover/env.sh
exec ssh -o StrictHostKeyChecking=accept-new $ROVER
