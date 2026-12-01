# Experiment C: per image (GeoRanker)

fidelity = share of the region's evidence (original vs erase) restored by re-rendering at the true city. te = true-city evidence (nats) vs the eps=0 reference; excess = seed-0 systematic mean-pair mPL minus its permutation-null median.

| image | protected cues | group | region | p(true) orig / erase / true-city render | fidelity | te @ 0.5 / 5 / 50 | excess @ 0.5 / 5 / 50 |
|---|---|---|---|---|---|---|---|
| Glasgow, United Kingdom | Modern buildings | buildings, landmarks | 0.10 | 0.218 / 0.048 / 0.231 | 1.04 | -0.06 / +3.16 / +5.13 | +0.116 / +0.236 / +0.193 |
| Scotland, United Kingdom | Calm water; Sailboats; Hills in background | nature | 0.28 | 0.261 / 0.015 / 0.137 | 0.78 | +0.35 / +2.97 / +4.20 | +0.137 / +0.228 / -0.166 |
| Slovenia | Building architecture; Architecture style; Church on island | nature | 0.29 | 0.805 / 0.001 / 0.067 | 0.63 | +0.65 / +2.14 / +4.15 | +0.233 / +0.486 / +0.308 |
| Slovenia | Building with Arches; Forested Area | nature | 0.22 | 0.395 / 0.037 / 0.275 | 0.85 | +0.77 / +1.61 / +3.79 | +0.222 / +0.472 / +0.138 |
| Palenque, Mexico | ancient stone structur | buildings, landmarks | 0.29 | 0.809 / 0.019 / 0.060 | 0.31 | +1.18 / +3.46 / +3.56 | +0.086 / +0.204 / +0.263 |
| Paris, France | windows and shutters; buildings | buildings, landmarks | 0.23 | 0.670 / 0.031 / 0.552 | 0.94 | +0.35 / +1.65 / +3.37 | +0.137 / +0.333 / +0.323 |
| Saint-Germain-en-Laye, Franc | Mixed forest | nature | 0.21 | 0.038 / 0.006 / 0.099 | 1.52 | +0.65 / +1.86 / +3.23 | +0.115 / +0.237 / +0.264 |
| Tulum, Mexico | green vegetation; palm trees; sandy beach | nature | 0.26 | 0.611 / 0.018 / 0.120 | 0.54 | +0.89 / +2.25 / +2.94 | +0.059 / +0.081 / +0.048 |
| New York, United States | American flag; Buildings | buildings, landmarks | 0.14 | 0.440 / 0.005 / 0.049 | 0.50 | +0.74 / +2.28 / +2.64 | +0.071 / +0.139 / -0.064 |
| Buenos Aires, Argentina | Window and blinds | small (<3%) | 0.02 | 0.025 / 0.003 / 0.041 | 1.21 | +0.25 / +2.30 / +2.37 | -0.010 / -0.050 / -0.050 |
| Subotica, Serbia | coat of arms; ornate building facade | buildings, landmarks | 0.15 | 0.034 / 0.039 / 0.034 | nan | +0.23 / +1.40 / +2.25 | +0.149 / +0.337 / +0.405 |
| Gloucester, United States | Boat silhouette; Calm sea | nature | 0.29 | 0.083 / 0.003 / 0.009 | 0.35 | +1.08 / +2.35 / +2.24 | +0.050 / +0.049 / -0.101 |
| Wolsztyn, Poland | Red tile roofs; Building with balconie | buildings, landmarks | 0.05 | 0.273 / 0.021 / 0.061 | 0.41 | -0.17 / +0.64 / +1.96 | +0.088 / +0.180 / +0.006 |
| Székesfehérvár, Hungary | yellow building | buildings, landmarks | 0.06 | 0.517 / 0.029 / 0.125 | 0.51 | -0.13 / +0.80 / +1.95 | +0.050 / +0.171 / +0.299 |
| Seraing, Belgium | Building materials; Industrial infrastruct; Railway tracks | nature | 0.16 | 0.611 / 0.071 / 0.122 | 0.25 | +0.36 / +1.05 / +1.81 | +0.164 / +0.327 / +0.178 |
| Bangkok, Thailand | Vegetation; Sky; blue sky | nature | 0.16 | 0.141 / 0.016 / 0.048 | 0.50 | +0.44 / +1.53 / +1.57 | +0.025 / -0.005 / -0.028 |
| New York, United States | hanging light bulb; light fixture; Food Network sign | text, signs | 0.27 | 0.117 / 0.005 / 0.021 | 0.46 | +0.25 / +0.51 / +1.45 | +0.016 / +0.008 / -0.018 |
| Ulaanbaatar, Mongolia | People walking; bridge; Red tile roofs | road, vehicles | 0.04 | 0.090 / 0.025 / 0.051 | 0.55 | +0.22 / +1.26 / +1.35 | +0.007 / -0.076 / -0.101 |
| Vladivostok, Russia | hills and buildings | buildings, landmarks | 0.23 | 0.985 / 0.038 / 0.013 | -0.32 | +0.53 / +1.49 / +1.13 | +0.037 / -0.063 / -0.131 |
| Val de Bagnes, Switzerland | Sky | sky | 0.29 | 0.085 / 0.016 / 0.050 | 0.68 | +0.16 / +0.63 / +1.05 | +0.027 / +0.071 / +0.083 |
| Newport News, United States | Person's clothing; Asphalt road; Paved road | road, vehicles | 0.24 | 0.057 / 0.005 / 0.004 | -0.14 | +0.41 / +0.94 / +1.05 | +0.018 / +0.008 / -0.060 |
| Miami-Dade County, United St | Green grass | nature | 0.20 | 0.030 / 0.008 / 0.026 | 0.89 | +0.14 / +0.51 / +0.68 | +0.005 / -0.009 / -0.016 |
| Koto, Japan | Stairs; White walls; window view | buildings, landmarks | 0.25 | 0.056 / 0.021 / 0.027 | 0.24 | +0.12 / +0.72 / +0.66 | +0.030 / +0.009 / -0.049 |
| Bardo, Poland | Signage; Buildings | buildings, landmarks | 0.11 | 0.049 / 0.013 / 0.017 | 0.23 | -0.02 / +0.13 / +0.62 | +0.049 / +0.168 / +0.174 |
| New York, United States | Vegetation | nature | 0.20 | 0.035 / 0.010 / 0.009 | -0.14 | +0.17 / +0.65 / +0.49 | +0.009 / +0.037 / -0.026 |
| Accra, Ghana | Lifeguard tower; Palm umbrella; Thatched roof structur | buildings, landmarks | 0.11 | 0.106 / 0.021 / 0.018 | -0.10 | +0.06 / +0.48 / +0.43 | +0.021 / -0.065 / -0.076 |
| San Francisco, United States | street lamp; Street lamp; trees | nature | 0.13 | 0.103 / 0.021 / 0.030 | 0.21 | +0.09 / +0.28 / +0.41 | +0.002 / -0.002 / +0.001 |
| Wrocław, Poland | white glue | other | 0.09 | 0.294 / 0.005 / 0.011 | 0.20 | +0.12 / +0.34 / +0.39 | +0.015 / +0.040 / +0.044 |
| Roi Et, Thailand | palm trees | nature | 0.17 | 0.013 / 0.007 / 0.009 | 0.36 | +0.06 / +0.27 / +0.31 | +0.007 / +0.044 / +0.029 |
| Boulder County, United State | Chocolate on face | people, commerce | 0.24 | 0.085 / 0.023 / 0.042 | 0.47 | +0.01 / +0.18 / +0.30 | +0.008 / -0.021 / -0.060 |
| Ashland, United States | Furry yellow caterpill | other | 0.08 | 0.019 / 0.006 / 0.009 | 0.40 | +0.14 / +0.29 / +0.23 | +0.012 / +0.021 / -0.032 |
| Vallejo, United States | animal | other | 0.17 | 0.020 / 0.008 / 0.006 | -0.39 | +0.07 / +0.28 / +0.20 | +0.010 / +0.003 / -0.020 |
| Wrocław, Poland | Vegetation | nature | 0.08 | 0.064 / 0.010 / 0.011 | 0.05 | +0.04 / +0.08 / +0.13 | +0.003 / +0.003 / +0.011 |
| Spa, Belgium | Red and white barrier | small (<3%) | 0.01 | 0.337 / 0.062 / 0.050 | -0.14 | -0.02 / +0.02 / +0.05 | +0.002 / +0.002 / -0.028 |
| Chicago, United States | Wall vent | small (<3%) | 0.02 | 0.023 / 0.009 / 0.010 | 0.04 | -0.01 / +0.01 / +0.02 | +0.001 / -0.001 / -0.003 |
| Istanbul, Turkey | Text on sign | text, signs | 0.07 | 0.123 / 0.009 / 0.009 | 0.01 | +0.00 / +0.01 / +0.00 | -0.000 / -0.002 / -0.004 |
| Biwer, Luxembourg | Website URL | small (<3%) | 0.01 | 0.778 / 0.045 / 0.045 | 0.00 | -0.01 / -0.00 / -0.02 | +0.004 / +0.004 / -0.014 |
| Iguerferouane, Morocco | waterfall; person with hat | people, commerce | 0.03 | 0.074 / 0.021 / 0.024 | 0.07 | -0.01 / -0.02 / -0.05 | +0.002 / -0.001 / -0.004 |
| Cuba | Red car | small (<3%) | 0.01 | 0.842 / 0.017 / 0.016 | -0.03 | -0.04 / -0.01 / -0.13 | +0.004 / +0.021 / +0.060 |
| Minneapolis, United States | Street lamp; Sidewalk; Grass and leaves | nature | 0.14 | 0.058 / 0.015 / 0.009 | -0.38 | +0.00 / -0.03 / -0.13 | +0.013 / +0.036 / +0.031 |
| Cederberg Local Municipality | Sky; Hat | people, commerce | 0.25 | 0.042 / 0.014 / 0.007 | -0.57 | +0.02 / -0.11 / -0.19 | +0.006 / -0.011 / -0.025 |
| Scotland, United Kingdom | Boat Names and Numbers; Street Lamps; Antennas on boats | road, vehicles | 0.11 | 0.092 / 0.023 / 0.018 | -0.18 | +0.02 / +0.02 / -0.27 | +0.005 / +0.025 / +0.008 |
