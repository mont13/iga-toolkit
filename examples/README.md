# examples

`synthetic_demo.py` runs the evaluation path of the methodology on synthetic data in a few minutes on a
CPU, without training, robot, camera or GPU:

1. renders a validation set (session S2, 4 layouts) and a test set (session S3, 8 layouts) with
   `data_gen/render_dataset.py`;
2. runs the zero-shot detector OWLv2 (`eval/zero_shot.py`) on S2 and chooses its score threshold there;
3. answers on S3 with that threshold;
4. evaluates the answers with `eval/evaluate.py`: validity, response time, position error in mm, success
   within 5/10/20 mm with 95 % bootstrap intervals over layouts.

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-eval.txt
python examples/synthetic_demo.py --out runs/demo
```

The first run downloads the OWLv2 weights (about 0.6 GB) into the Hugging Face cache (`HF_HOME`).
Output: `runs/demo/test/eval/summary.json`, `table.md` (Czech column names), `rows.jsonl`, and a short
English summary in `runs/demo/demo_summary.json`. The answers on S3 (`runs/demo/test/owlv2_predictions.jsonl`)
can also be replayed in a URSim container with `tests/ursim/run_ursim_approach.py --a7-dir runs/demo`.

The numbers are a software check on synthetic images, not a measurement.
