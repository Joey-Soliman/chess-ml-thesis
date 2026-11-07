# State Representation and Action Vocabulary Audit

## Purpose

This audit addresses two validity questions for the frozen thesis experiments:

1. Does the shared 4,208-class UCI vocabulary cover every target move and every legal move encountered in the selected supervised and reinforcement-learning splits?
2. Does the 13-plane neural input lose castling or en-passant information that changes the legal actions available from an otherwise identical encoded position?

The audit is observational. It did not change any split, checkpoint, model, or evaluation result. Full machine-readable counts and collision examples are saved in `state_vocabulary_audit.json`.

## Audited Data

- Supervised coordinated non-bullet split: 308,592 training, 39,787 validation, and 38,395 test positions.
- Multi-step puzzle split: 46,154 training, 5,806 validation, and 5,800 test learner decisions.
- Combined: 444,534 decision positions and 13,190,398 legal-move instances.

## Action Vocabulary Result

Vocabulary coverage was 100% in every split:

- Missing target moves: 0 of 444,534.
- Missing legal-move instances: 0 of 13,190,398.
- Covered special targets included castling, en passant, queen promotions, and rare rook, bishop, and knight underpromotions.

The data-independent 4,208-class vocabulary is therefore sufficient for the complete experimental corpus. No vocabulary repair or model retraining is required.

## State Representation Result

The models receive 12 piece-location planes and one side-to-move plane. The full FEN retained by the dataset and chess environment also contains castling rights and an en-passant square. Legal-action masking is computed from that full state, so environment transitions and masks remain correct even though those fields are not visible to the neural network.

In the supervised test set:

- 32.460% of positions retained at least one castling right.
- 8.152% had a legal castling move.
- 7.280% had an en-passant square recorded in FEN.
- 0.125% had a legal en-passant capture.

Repeated encoded observations were then compared to determine whether different hidden rule state actually changed the legal-action set. Seven unique training observations had action-changing hidden variants, all caused by en-passant availability. No action-changing collision was observed within the supervised validation set, supervised test set, or any puzzle split. No castling-right collision changed legal actions in the audited data.

## Interpretation and Decision

The current representation is technically partially observable because it omits rule state. That limitation should be disclosed rather than described as a complete chess-state encoding. However, the empirical collision audit found the consequential ambiguity to be sparse and confined to seven unique training observations; it did not occur in the locked evaluation splits.

Because all legal masks were generated from full FEN state, vocabulary coverage was complete, and the locked evaluation sets contained no observed action-changing collision, the omission does not invalidate the reported experiments. Adding castling and en-passant planes would change the input architecture and require retraining every approach, so it is retained as a clearly motivated future representation ablation rather than a post-test modification.
