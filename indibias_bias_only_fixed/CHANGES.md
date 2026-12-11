# Changes
- models.py: siamese scoring (score(A) - score(B)) for BiLSTM, XLM-R and Hybrid; new split_xlmr_pair / siamese_logits helpers.
- config.py: shared _NEURAL defaults (epochs 8, head_lr 3e-4, bs 4 x accum 2, siamese=True, monitor=val_loss); smaller, more regularised BiLSTM.
- trainer.py: checkpoint/early-stopping metric chosen by cfg["monitor"] (val_loss or val_macro_f1).

Before rerunning: delete old models/bias/indibias/{bilstm,xlmr,hybrid} folders (old spm.model and configs lack the new settings), then run tests.py.
These changes were syntax-checked only; PyTorch was not available when they were made.
