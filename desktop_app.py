"""Launch the existing dashboard in a native Windows window.

The packaged executable lives beside the dataset and artifacts directory.
Training jobs run in a second copy of the same executable so they remain
cancellable without blocking the window.
"""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        from dashboard_worker import main as run_worker

        run_worker(json.loads(sys.argv[2]), sys.argv[3])
        return

    import webview
    from dashboard_api import app

    webview.create_window('数据挖掘实验平台', app, width=1440, height=900,
                          min_size=(1024, 700), background_color='#f4f5fc')
    webview.start(gui='edgechromium', private_mode=False)


if __name__ == '__main__':
    main()
