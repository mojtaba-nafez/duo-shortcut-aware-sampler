"""Entry point for Sudoku runs.

Same as main.py, plus: data.train=sudoku is served by sudoku.py,
mode=sudoku_eval runs the Sudoku evaluation, and fp32 matmuls use TF32
(+matmul_precision=highest turns that off). It patches dataloader in memory
only and changes no file, so jobs launched with main.py from this repo (e.g.
the TinyGSM run) are unaffected.

  python -u sudoku_main.py data=sudoku data.difficulty=hard ...                                   (train)
  python -u sudoku_main.py data=sudoku mode=sudoku_eval eval.checkpoint_path=... ++sudoku_eval.steps=[180] ...
"""
import hydra
import lightning as L
import torch

import main  # registers the OmegaConf resolvers; reuses main._train / main._eval_ppl / main._print_config
import algo
import dataloader
import sudoku
import utils

_get_tokenizer, _get_dataloaders = (dataloader.get_tokenizer,
                                    dataloader.get_dataloaders)


def _get_tokenizer_with_sudoku(config):
  if config.data.tokenizer_name_or_path == 'sudoku':
    return sudoku.SudokuTokenizer()
  return _get_tokenizer(config)


def _get_dataloaders_with_sudoku(config, tokenizer, *a, **k):
  fn = (sudoku.get_dataloaders if config.data.train == 'sudoku'
        else _get_dataloaders)
  return fn(config, tokenizer, *a, **k)


dataloader.get_tokenizer = _get_tokenizer_with_sudoku
dataloader.get_dataloaders = _get_dataloaders_with_sudoku


@hydra.main(version_base=None, config_path='configs', config_name='config')
def run(config):
  L.seed_everything(config.seed)
  torch.set_float32_matmul_precision(config.get('matmul_precision', 'high'))
  main._print_config(config, resolve=True, save_cfg=True)
  logger = utils.get_logger(__name__)
  tokenizer = dataloader.get_tokenizer(config)
  model = {'duo_base': algo.DUO_BASE, 'duo': algo.DUO, 'mdlm': algo.MDLM,
           'ar': algo.AR}[config.algo.name]
  run_mode = {'sudoku_eval': sudoku.sudoku_eval,
              'ppl_eval': main._eval_ppl}.get(config.mode, main._train)
  run_mode(diffusion_model=model, config=config, tokenizer=tokenizer,
           logger=logger)


if __name__ == '__main__':
  run()
