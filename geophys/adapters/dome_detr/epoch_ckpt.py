"""H12 ctrl 的每 epoch 存档：续训时在每个训练 epoch 之后另存完整检查点 epoch<编号>.pth（与 best_stg2.pth 同格式）。

为什么需要：Dome-DETR 在 stop_epoch 之后只在验证 AP 提升时写 best_stg2.pth、不写 last.pth（manifest dome.solver.save_best_stg2），
而 H12 的 ctrl 要按 holdout **AP_vt** 在 {起点, 每个额外 epoch} 中选模（设计第 4 节），所以每个额外 epoch 的权重都要留下。

改动来源（manifest id，third_party/extraction_manifest.yaml）：
  dome.solver.tasks / dome.train.solver_from_tasks / dome.cfg.task_detection   train.py 按 task 名在 TASKS 中取求解器类
  dome.solver.fit / dome.solver.evaluate_import   fit 通过 det_solver 模块里的名字 evaluate 调用评测
  dome.solver.fit_calls_train / dome.solver.base_train / dome.solver.setup_last_epoch / dome.core.last_epoch_default / dome.solver.train_resume
                                 fit 先调用 self.train()：_setup 把 last_epoch 设为 -1，有 -r 时再恢复 → train() 之后的 last_epoch 即续训起点
  dome.solver.last_epoch_increment / dome.solver.fit_evaluate_epoch   每个 epoch 先训练、last_epoch += 1，再评测
  dome.solver.state_dict / dome.dist.save_on_master   检查点 = solver.state_dict()，只在主进程写
与原实现的差异：
  1. 只有设置环境变量 GEOPHYS_SAVE_EVERY_EPOCH=1 时，导入本模块才把 TASKS["detection"] 换成子类 EpochCkptDetSolver；未设置时什么都不改。
  2. 子类不复制训练循环：fit() 期间把 det_solver 模块里的 evaluate 临时换成包装函数（调用原函数，返回后存档），fit 结束（含异常）恢复原函数。
  3. 存档时机 = 每次评测返回之后，此时 last_epoch 已是刚训练完的 epoch 编号；存的就是刚被评测的状态（EMA、模型、优化器、调度器）。
     续训起点的那次评测（last_epoch 未变）不存：它就是输入的检查点。从头训练时起点为 −1，每个 epoch 都存。
  4. 训练、评测、best_stg1/2 的写法与原版逐字相同（只多写文件）。
运行状态：tests/test_h12_ctrl.py 用假的求解器与假评测函数测试包装逻辑（已运行，见该文件）；真实续训见 H12 步骤 4 的运行。
"""
from __future__ import annotations

import os

ENV = "GEOPHYS_SAVE_EVERY_EPOCH"


def ckpt_name(epoch):
    return f"epoch{epoch:04d}.pth"


def wrap_evaluate(orig, solver, start_epoch, save):
    """返回替换 evaluate 的函数：调用 orig；若 solver.last_epoch 已超过续训起点，则 save(state, 路径)。"""
    def evaluate(*args, **kwargs):
        out = orig(*args, **kwargs)
        if solver.output_dir and solver.last_epoch > start_epoch:
            save(solver.state_dict(), solver.output_dir / ckpt_name(solver.last_epoch))
            print(f"[geophys] 已存档 epoch {solver.last_epoch} → {ckpt_name(solver.last_epoch)}")
        return out
    return evaluate


def make_subclass(base, solver_module, save):
    class EpochCkptDetSolver(base):
        def train(self):
            # BaseSolver.train：_setup 把 last_epoch 设为 cfg.last_epoch（-1），有 -r 时再从检查点恢复 → 之后的值就是起点
            super().train()
            self._geophys_start = self.last_epoch

        def fit(self):
            orig = solver_module.evaluate
            solver = self

            def evaluate(*a, **k):
                return wrap_evaluate(orig, solver, solver._geophys_start, save)(*a, **k)

            solver_module.evaluate = evaluate
            try:
                return super().fit()
            finally:
                solver_module.evaluate = orig
    return EpochCkptDetSolver


def install():
    if os.environ.get(ENV) != "1":
        return False
    from src.misc import dist_utils
    import src.solver as solvers
    import src.solver.det_solver as det_solver
    base = solvers.TASKS["detection"]
    solvers.TASKS["detection"] = make_subclass(base, det_solver, dist_utils.save_on_master)
    print(f"[geophys] {ENV}=1：每个训练 epoch 之后另存检查点")
    return True


install()
