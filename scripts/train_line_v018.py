"""Run v0.18 with a separate checkpoint namespace and adaptive initialization from scratch."""
import sys
from pathlib import Path
import train_line_v017b as trainer

if __name__ == '__main__':
    sys.argv.extend(['--profile','v018'])
    if '--output' not in sys.argv:
        sys.argv.extend(['--output', str(Path(__file__).resolve().parents[1]/'outputs/line-v018')])
    try:
        trainer.main()
    except BlockingIOError:
        # A supervisor/manual launch race must not mark the owning run failed.
        print('Another trainer owns this run; leaving its state unchanged.',flush=True)
        raise SystemExit(0)
    except Exception as error:
        trainer.common.status(phase='error',error=str(error))
        raise
