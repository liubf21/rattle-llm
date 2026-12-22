# SPDX-License-Identifier: Apache-2.0
"""Lightweight Bazel test rule for CLI integration regressions without external rule deps."""

def _cli_py_test_impl(ctx):
    launcher = ctx.actions.declare_file(ctx.label.name + "_launcher.sh")
    ctx.actions.write(
        output = launcher,
        content = (
            "#!/usr/bin/env bash\n"
            + "set -euo pipefail\n"
            + "ROOT=\"${TEST_SRCDIR}/${TEST_WORKSPACE}\"\n"
            + "exec python3 \"${ROOT}/" + ctx.file.script.short_path + "\" "
            + "--cli \"${ROOT}/" + ctx.executable.cli.short_path + "\" \"$@\"\n"
        ),
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = [ctx.file.script, ctx.executable.cli])
    return [DefaultInfo(executable = launcher, runfiles = runfiles)]

cli_py_test = rule(
    implementation = _cli_py_test_impl,
    attrs = {
        "script": attr.label(allow_single_file = [".py"], mandatory = True),
        "cli": attr.label(executable = True, cfg = "target", mandatory = True),
    },
    test = True,
)
