'use strict';

// Paired radar measurements and matching WX Viewer screenshots.
const radarCases = [
  {
    "start": 5,
    "lead": 1,
    "csv": "05z-radar.csv",
    "trackedLive": true,
    "pairs": 667381,
    "contrast": 3.8973882093251504,
    "previous": [
      3.0766140936573394,
      0.8851071753941727,
      0.3604004690961213,
      0.6861376138375671
    ],
    "tracking": [
      2.415021553934321,
      3.2517859041605948,
      0.3503077334760503,
      0.7802085455685748
    ],
    "observed": "06z-observations.png",
    "launch": "05z-launch.png",
    "tracked": "05z-hour-1-tracked.png",
    "old": "05z-hour-1-original.png"
  },
  {
    "start": 5,
    "lead": 2,
    "csv": "05z-radar.csv",
    "trackedLive": true,
    "pairs": 665817,
    "contrast": 3.970574796673673,
    "previous": [
      3.4296901255825567,
      0.8806548860782608,
      0.3017035503900653,
      0.6692733755740793
    ],
    "tracking": [
      2.9146319635423055,
      2.9931670959280816,
      0.2957904532515875,
      0.7210937820065971
    ],
    "observed": "07z-observations.png",
    "launch": "05z-launch.png",
    "tracked": "05z-hour-2-tracked.png",
    "old": "05z-hour-2-original.png"
  },
  {
    "start": 5,
    "lead": 3,
    "csv": "05z-radar.csv",
    "trackedLive": true,
    "pairs": 657022,
    "contrast": 3.9412592942985114,
    "previous": [
      3.3694389687819823,
      0.9229785791234216,
      0.17278617710583152,
      0.4731363377389119
    ],
    "tracking": [
      3.1345975324351634,
      2.73885634260836,
      0.21452833561766282,
      0.58818657932729
    ],
    "observed": "08z-observations.png",
    "launch": "05z-launch.png",
    "tracked": "05z-hour-3-tracked.png",
    "old": "05z-hour-3-original.png"
  },
  {
    "start": 2,
    "lead": 1,
    "csv": "02z-hour-1-tracked.csv",
    "trackedLive": false,
    "pairs": 667084,
    "contrast": 3.9900036631834954,
    "previous": [
      3.5678055837188687,
      0.9035852681443148,
      0.42466521940629803,
      0.7758266586922424
    ],
    "tracking": [
      2.798887696894405,
      3.291298609145428,
      0.3942720345663154,
      0.8370749831508902
    ],
    "observed": "03z-observations.png",
    "launch": "02z-launch.png",
    "tracked": "02z-hour-1-tracked.png",
    "old": "02z-hour-1-original.png"
  }
];
