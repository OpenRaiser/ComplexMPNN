"""Initialize the Explorer notebook from this checkout."""

import subprocess
import sys
from pathlib import Path


def start():
    release = Path(__file__).resolve().parent
    if not (release / 'weights' / 'complexmpnn.pt').is_file():
        # Older notebooks used a sparse checkout containing only the viewer.
        subprocess.run(['git', '-C', str(release), 'sparse-checkout', 'add',
                        'complexmpnn', 'examples', 'inference', 'src', 'weights'], check=True)

    root = str(release)
    if root not in sys.path:
        sys.path.insert(0, root)
    import complexmpnn

    if Path(complexmpnn.__file__).resolve().parent != release / 'complexmpnn':
        raise RuntimeError('Restart the session and rerun Setup to load this checkout.')

    from complexmpnn import explorer
    from complexmpnn.explorer import live

    device = explorer.setup(quiet=True)
    if device != 'cuda':
        raise RuntimeError('Choose a GPU under Runtime → Change runtime type, reconnect, and rerun Setup.')

    import torch
    print(f'GPU: {torch.cuda.get_device_name()}')
    return release, device, explorer, live


if __name__ == '__main__':
    from IPython.display import display

    release, device, explorer, live = start()
    if '--no-banner' not in sys.argv[1:]:
        display(explorer.header())
