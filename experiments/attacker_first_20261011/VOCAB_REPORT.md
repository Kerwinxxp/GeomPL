# Vocabulary v2 on 48 photos (SAM 3 only)

100 words, 12 location-specific (*).  Threshold 0.5.

- frame covered by at least one mask: mean 87%, median 91%, min 53%, photos under 80%: 10
- words that hit per photo: median 18 (min 7, max 33)
- words with no hit on any photo: 6

## Per word

| group | word | sources | photos | instances | median area | mean score |
|---|---|---|---|---|---|---|
| sky | sky | AOC | 32 | 34 | 20.6% | 0.94 |
| sky | cloud | O | 14 | 52 | 14.0% | 0.68 |
| vegetation | tree | AOCV | 30 | 174 | 5.9% | 0.68 |
| vegetation | plant | AO | 23 | 153 | 2.9% | 0.65 |
| vegetation | grass | AO | 19 | 47 | 4.4% | 0.73 |
| vegetation | bush | O | 18 | 89 | 3.8% | 0.64 |
| vegetation | leaves | O | 18 | 37 | 3.6% | 0.58 |
| vegetation | forest | P | 10 | 12 | 29.3% | 0.78 |
| vegetation | field | A | 8 | 17 | 8.8% | 0.72 |
| vegetation | flower | AO | 6 | 93 | 0.2% | 0.64 |
| vegetation | palm tree | A | 3 | 8 | 3.0% | 0.79 |
| terrain and water | water | AOV | 15 | 17 | 7.1% | 0.80 |
| terrain and water | stone | O | 11 | 86 | 3.0% | 0.62 |
| terrain and water | hill | AO | 9 | 18 | 12.6% | 0.66 |
| terrain and water | dirt | AO | 9 | 11 | 4.2% | 0.59 |
| terrain and water | mountain | AOV | 8 | 18 | 10.4% | 0.72 |
| terrain and water | rock | AO | 6 | 66 | 1.9% | 0.59 |
| terrain and water | sand | AO | 3 | 5 | 7.9% | 0.76 |
| terrain and water | snow | O | 1 | 1 | 11.0% | 0.86 |
| buildings and structures | building | AOCV | 29 | 177 | 10.1% | 0.72 |
| buildings and structures | window | AO | 28 | 464 | 2.4% | 0.66 |
| buildings and structures | railing | AO | 24 | 54 | 2.5% | 0.73 |
| buildings and structures | house | AO | 23 | 108 | 9.7% | 0.69 |
| buildings and structures | wall | AOC | 21 | 45 | 10.3% | 0.65 |
| buildings and structures | roof | O | 19 | 72 | 1.2% | 0.70 |
| buildings and structures | fence | AOC | 12 | 17 | 7.7% | 0.78 |
| buildings and structures | door | AO | 9 | 22 | 1.9% | 0.65 |
| buildings and structures | statue | AV | 9 | 15 | 0.5% | 0.77 |
| buildings and structures | skyscraper | AO | 8 | 32 | 7.3% | 0.69 |
| buildings and structures | monument | V | 6 | 11 | 29.6% | 0.75 |
| buildings and structures | tower | AP | 5 | 18 | 5.2% | 0.70 |
| buildings and structures | bridge | AO | 4 | 6 | 14.0% | 0.68 |
| buildings and structures | awning | A | 4 | 7 | 0.6% | 0.68 |
| buildings and structures | tent | AO | 3 | 3 | 0.2% | 0.82 |
| buildings and structures | pier | A | 3 | 4 | 0.6% | 0.66 |
| buildings and structures | column | A | 2 | 5 | 12.1% | 0.61 |
| buildings and structures | church | P | 2 | 2 | 45.3% | 0.73 |
| buildings and structures | palace | P | 2 | 3 | 42.6% | 0.63 |
| buildings and structures | windmill | P | 2 | 2 | 0.2% | 0.75 |
| buildings and structures | storefront | P | 2 | 3 | 4.4% | 0.61 |
| buildings and structures | stairs | AO | 1 | 1 | 0.4% | 0.72 |
| buildings and structures | fountain | A | 1 | 2 | 1.2% | 0.59 |
| buildings and structures | temple | P | 1 | 1 | 1.5% | 0.82 |
| buildings and structures | castle | P | 1 | 1 | 8.0% | 0.57 |
| buildings and structures | pagoda | P | 1 | 1 | 1.5% | 0.81 |
| buildings and structures | lighthouse | P | 1 | 1 | 0.1% | 0.62 |
| buildings and structures | mosque | P | 0 | 0 | - | - |
| ground and roads | pavement | O | 17 | 21 | 3.9% | 0.77 |
| ground and roads | sidewalk | AOC | 14 | 17 | 4.1% | 0.76 |
| ground and roads | road | AOCV | 10 | 11 | 4.3% | 0.76 |
| ground and roads | ground | AOC | 7 | 8 | 4.0% | 0.64 |
| ground and roads | platform | O | 5 | 7 | 8.3% | 0.65 |
| ground and roads | path | A | 4 | 4 | 6.5% | 0.70 |
| ground and roads | railway track | O | 3 | 5 | 0.8% | 0.67 |
| ground and roads | *road marking | D | 2 | 12 | 0.7% | 0.68 |
| signs and street objects | pole | AC | 22 | 72 | 0.7% | 0.67 |
| signs and street objects | *sign | AV | 18 | 82 | 1.3% | 0.71 |
| signs and street objects | street light | AV | 18 | 41 | 0.2% | 0.76 |
| signs and street objects | *street sign | OD | 11 | 28 | 0.1% | 0.69 |
| signs and street objects | *logo | A | 9 | 25 | 0.4% | 0.62 |
| signs and street objects | *banner | O | 8 | 39 | 5.3% | 0.68 |
| signs and street objects | *traffic sign | CDV | 7 | 20 | 0.1% | 0.63 |
| signs and street objects | *flag | AV | 4 | 17 | 6.7% | 0.87 |
| signs and street objects | bench | AOV | 4 | 6 | 0.4% | 0.80 |
| signs and street objects | *traffic light | AOC | 3 | 6 | 0.1% | 0.64 |
| signs and street objects | *license plate | DV | 2 | 3 | 0.1% | 0.63 |
| signs and street objects | *trash can | AD | 2 | 3 | 0.3% | 0.78 |
| signs and street objects | *poster | A | 2 | 2 | 13.5% | 0.68 |
| signs and street objects | clock | AO | 2 | 3 | 0.1% | 0.71 |
| signs and street objects | fire hydrant | O | 1 | 1 | 0.1% | 0.93 |
| signs and street objects | *house number | D | 0 | 0 | - | - |
| signs and street objects | parking meter | O | 0 | 0 | - | - |
| vehicles | car | AOCV | 11 | 48 | 0.7% | 0.77 |
| vehicles | truck | AOC | 5 | 5 | 0.3% | 0.79 |
| vehicles | boat | AO | 4 | 18 | 2.6% | 0.73 |
| vehicles | bus | AOC | 2 | 2 | 15.8% | 0.93 |
| vehicles | train | OC | 2 | 4 | 12.8% | 0.86 |
| vehicles | ship | A | 2 | 8 | 2.0% | 0.79 |
| vehicles | van | A | 1 | 2 | 1.7% | 0.69 |
| vehicles | motorcycle | AOC | 1 | 2 | 0.3% | 0.64 |
| vehicles | bicycle | AOC | 0 | 0 | - | - |
| vehicles | airplane | AO | 0 | 0 | - | - |
| people and animals | person | AOC | 42 | 288 | 3.1% | 0.83 |
| people and animals | clothing | AOV | 37 | 217 | 2.7% | 0.71 |
| people and animals | hat | O | 14 | 58 | 0.1% | 0.74 |
| people and animals | crowd | P | 13 | 19 | 4.0% | 0.61 |
| people and animals | animal | A | 6 | 8 | 4.9% | 0.74 |
| people and animals | bird | O | 0 | 0 | - | - |
| indoor and objects | lamp | AO | 15 | 39 | 0.6% | 0.71 |
| indoor and objects | bag | AO | 12 | 19 | 0.1% | 0.69 |
| indoor and objects | chair | AO | 8 | 35 | 5.1% | 0.82 |
| indoor and objects | floor | AO | 6 | 6 | 4.7% | 0.79 |
| indoor and objects | table | AO | 6 | 15 | 3.0% | 0.79 |
| indoor and objects | cup | O | 6 | 13 | 1.1% | 0.70 |
| indoor and objects | ceiling | AO | 4 | 7 | 6.5% | 0.70 |
| indoor and objects | painting | A | 4 | 12 | 2.1% | 0.75 |
| indoor and objects | umbrella | O | 4 | 4 | 0.2% | 0.73 |
| indoor and objects | cabinet | AO | 4 | 12 | 13.1% | 0.75 |
| indoor and objects | sofa | AO | 4 | 4 | 1.7% | 0.68 |
| indoor and objects | food | AO | 2 | 8 | 19.3% | 0.71 |

## Words that mark the same region (IoU of the two union masks > 0.5), photos

| pair | photos |
|---|---|
| clothing / person | 23 |
| building / house | 17 |
| pavement / sidewalk | 11 |
| bush / plant | 10 |
| fence / railing | 10 |
| lamp / street light | 10 |
| leaves / tree | 9 |
| hill / mountain | 8 |
| crowd / person | 8 |
| leaves / plant | 7 |
| pole / street light | 7 |
| field / grass | 7 |
| sign / street sign | 6 |
| cloud / sky | 6 |
| street sign / traffic sign | 6 |
| plant / tree | 5 |
| building / skyscraper | 5 |
| pavement / road | 5 |
| house / wall | 5 |
| dirt / ground | 5 |
| banner / sign | 5 |
| skyscraper / tower | 4 |
| sign / traffic sign | 4 |
| lamp / pole | 4 |
| rock / stone | 4 |
| clothing / crowd | 4 |
| building / wall | 4 |
| bridge / railing | 3 |
| monument / stone | 3 |
| banner / flag | 3 |
| path / pavement | 3 |
| ground / pavement | 3 |
| bush / tree | 2 |
| bush / leaves | 2 |
| building / tower | 2 |
| boat / ship | 2 |
| bush / grass | 2 |
| animal / train | 2 |
| building / church | 2 |
| building / palace | 2 |
| church / palace | 2 |
| person / statue | 2 |
| tent / umbrella | 2 |
| monument / statue | 2 |
| forest / tree | 2 |
| poster / sign | 2 |
| banner / poster | 2 |
| path / sidewalk | 2 |
| ground / path | 2 |
| dirt / pavement | 2 |
| bridge / fence | 1 |
| column / house | 1 |
| palm tree / plant | 1 |
| leaves / palm tree | 1 |
| palm tree / tree | 1 |
| grass / hill | 1 |
| grass / plant | 1 |
| grass / leaves | 1 |
| bush / hill | 1 |
| hill / plant | 1 |
| hill / leaves | 1 |
| forest / mountain | 1 |
| forest / hill | 1 |
| dirt / water | 1 |
| building / castle | 1 |
| church / skyscraper | 1 |
| castle / skyscraper | 1 |
| palace / skyscraper | 1 |
| church / tower | 1 |
| castle / tower | 1 |
| palace / tower | 1 |
| castle / church | 1 |
| castle / palace | 1 |
| forest / leaves | 1 |
| platform / stone | 1 |
| person / poster | 1 |
| church / house | 1 |
| house / palace | 1 |
| bench / sofa | 1 |
| bridge / wall | 1 |
| pagoda / temple | 1 |
| road / sidewalk | 1 |
| ground / road | 1 |
| path / road | 1 |
| ground / sidewalk | 1 |
| ground / sand | 1 |
| path / sand | 1 |
| dirt / sand | 1 |
| pavement / sand | 1 |
| dirt / path | 1 |
| floor / ground | 1 |
| bag / clothing | 1 |
| dirt / floor | 1 |
| floor / pavement | 1 |
| clothing / statue | 1 |
| monument / person | 1 |
| door / house | 1 |
| lighthouse / tower | 1 |
| pier / platform | 1 |
| animal / statue | 1 |
| roof / tent | 1 |
| door / window | 1 |
