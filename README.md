# spindlebench

How much can we trust automatic sleep-spindle detectors?

`spindlebench` is a small research toolkit that stress-tests rule-based sleep-spindle
detectors in four complementary ways:

1. **Simulation**: synthetic EEG with spindles inserted at known positions.
2. **Expert benchmark**: agreement with spindles scored by experts in the DREAMS Spindles
   database, using the event-matching methodology of Warby et al. (2014).
3. **False-positive filtering**: a lightweight classifier that removes detector false alarms.
4. **Pharmacological case study**: whether the temazepam effect on spindle density in the
   Sleep-EDF telemetry recordings depends on the detector you choose.

The literature basis, the options we considered and the decisions we took are in
[docs/design.md](docs/design.md).

Work in progress.
