"""Run v0.17C with a separate checkpoint namespace and balanced objectives."""
import sys
from pathlib import Path
import train_line_v017b as trainer

if __name__ == '__main__':
    sys.argv.extend(['--profile','v017c'])
    if '--output' not in sys.argv:
        sys.argv.extend(['--output', str(Path(__file__).resolve().parents[1]/'outputs/line-v017c')])
    try:
        trainer.main()
    except BlockingIOError:
        # A supervisor/manual launch race must not mark the owning run failed.
        print('Another trainer owns this run; leaving its state unchanged.',flush=True)
        raise SystemExit(0)
    except Exception as error:
        trainer.common.status(phase='error',error=str(error))
        raise
