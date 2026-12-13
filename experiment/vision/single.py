from vision.test_rgb import run, ROOT
if __name__=='__main__':
    # Developer-selected best live-only seed and a memory-free comparison.
    if not (ROOT/'initial-50-mean-fresh.csv').exists():
        run(('initial',50,'mean','fresh'))
    run(('live',50,43,'fresh'))
