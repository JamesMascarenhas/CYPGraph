# Add-on to the CYP patch. Run once, right after the patch cell, before launching a run.
# 1. Saves the CURRENT weights at every evaluation to the path in $LATEST_CKPT (if set),
#    because --save_model only keeps the best-validation epoch and a killed run never reaches its end.
# 2. Prints the optimizer's real learning rate, because the logged "lr:" field is the configured value.
# Both are wrapped so a failure prints a message and can never stop training. Log line format is unchanged.
p = 'evaluate.py'
s = open(p).read()
old = "                print(out_str)\n"
new = ("                try:\n"
       "                    _lp = os.environ.get('LATEST_CKPT', '')\n"
       "                    if _lp:\n"
       "                        torch.save(model.model.state_dict(), _lp + '.tmp')\n"
       "                        os.replace(_lp + '.tmp', _lp)\n"
       "                    print('[addon] epoch %d opt_lr=%.6f latest_ckpt=%s' % (e+1, model.optimizer.param_groups[0]['lr'], _lp or 'off'))\n"
       "                except Exception as _err:\n"
       "                    print('[addon] failed, training continues: %r' % (_err,))\n"
       "                print(out_str)\n")
if '[addon]' in s:
    print('add-on already applied')
else:
    assert s.count(old) == 1, 'anchor not found exactly once, do not start the run, tell Claude'
    open(p, 'w').write(s.replace(old, new))
    print('add-on applied')
import ast; ast.parse(open(p).read()); print('evaluate.py parses')
