# CSRSEF-glasses

Recording software featuring multiple sensors for Pragyan's CSRSEF project on Raspberry Pi Zero 2.

## Sensor Runtime (canonical)

1. Change into the runtime root:
   - `cd glasses`
2. Install dependencies:
   - `pip3 install -r sensors/requirements.txt`
3. Start a full session:
   - `python3 -m sensors.loggers.session_run`

Raw outputs are written under:
- `glasses/data/raw/sessions/<session>/`
- `glasses/data/logs/<session>.log`

## Supported sensors

- ADS1115 + GSR
- MAX3010x (heart rate / SpO2 raw channels)
- MPU6050
- MLX90614
- SPH0645 microphone (optional)
- Raspberry Pi camera module (optional)

## Troubleshooting

If you get `No module named sensors...`, you are not in the `glasses` directory. Run `cd glasses` first.
