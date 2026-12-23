# SPDX-License-Identifier: Apache-2.0
"""Lightweight Bazel test rule for CLI integration regressions without external rule deps."""

def _cli_py_test_impl(ctx):
    launcher = ctx.actions.declare_file(ctx.label.name + "_launcher.sh")
    files = [ctx.file.script, ctx.executable.cli]
    extra_flag = ""
    if ctx.executable.other_cli != None:
        files.append(ctx.executable.other_cli)
        extra_flag = " --other-cli \"${ROOT}/" + ctx.executable.other_cli.short_path + "\""
    ctx.actions.write(
        output = launcher,
        content = (
            "#!/usr/bin/env bash\n"
            + "set -euo pipefail\n"
            + "ROOT=\"${TEST_SRCDIR}/${TEST_WORKSPACE}\"\n"
            + "exec python3 \"${ROOT}/" + ctx.file.script.short_path + "\" "
            + "--cli \"${ROOT}/" + ctx.executable.cli.short_path + "\"" + extra_flag + " \"$@\"\n"
        ),
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = files)
    return [DefaultInfo(executable = launcher, runfiles = runfiles)]

cli_py_test = rule(
    implementation = _cli_py_test_impl,
    attrs = {
        "script": attr.label(allow_single_file = [".py"], mandatory = True),
        "cli": attr.label(executable = True, cfg = "target", mandatory = True),
        "other_cli": attr.label(executable = True, cfg = "target", mandatory = False),
    },
    test = True,
)
