// Words and sounds for each mudra. Edit freely: the keys must match the class
// names in assets/model.json. Order here is the order on the page and the
// order of the scale (Sa Re Ga Ma Pa Dha Ni Sa).
//
// DRAFT COPY: the meanings and usages below follow the Natya Shastra /
// Abhinaya Darpana lists of asamyuta hastas. Avanti to check and rewrite.

// Sa is D4. To move the whole scale, change every `note`.

export const MUDRAS = [
  {
    id: "pataka",
    name: "Pataka",
    translation: "the flag",
    shape: "An open palm with all four fingers straight and held together, the thumb bent in against the side of the palm.",
    meaning: "The first hand of the dance. Pataka can open a performance, give a blessing, or become clouds, a forest, a river, the night, the wind, or a door closing.",
    swara: "Sa", note: "D4",
  },
  {
    id: "tripataka",
    name: "Tripataka",
    translation: "the flag in three parts",
    shape: "Pataka (an open palm, fingers together), but with the ring finger bent down. That one finger is all that separates the two.",
    meaning: "A crown, a tree, a flame or the flicker of a lamp, an arrow in flight, the thunderbolt of Indra.",
    swara: "Re", note: "E4",
  },
  {
    id: "mushti",
    name: "Mushti",
    translation: "the fist",
    shape: "A closed fist: curl all four fingers into the palm and press the thumb over them. It reads as a fist whether the palm or the back of the hand faces you.",
    meaning: "Steadiness and resolve. Holding on to something, gripping a weapon, wrestling, courage.",
    swara: "Ga", note: "F#4",
  },
  {
    id: "shikhara",
    name: "Shikhara",
    translation: "the peak",
    shape: "Mushti, with the thumb raised straight up.",
    meaning: "Kama, the god of love, and his bow. A pillar, a husband, a question, an embrace, certainty, silence.",
    swara: "Ma", note: "G4",
  },
  {
    id: "suchi",
    name: "Suchi",
    translation: "the needle",
    shape: "Mushti, with the index finger pointing straight up.",
    meaning: "The number one. The sun, the whole world, the one supreme being. Also a warning, or asking \"what?\"",
    swara: "Pa", note: "A4",
  },
  {
    id: "mukula",
    name: "Mukula",
    translation: "the bud",
    shape: "A pinch with the whole hand: bring all five fingertips together to one point, so the hand closes like a bud.",
    meaning: "A water lily before it opens, eating, an offering, the five flower arrows of Kama.",
    swara: "Dha", note: "B4",
  },
  {
    id: "tamrachuda",
    name: "Tamrachuda",
    translation: "the rooster",
    shape: "A fist with the index finger raised and bent at the top joint, like a hook.",
    meaning: "A rooster and its copper crest. Also a crane, a camel, a calf, and the act of writing.",
    swara: "Ni", note: "C#5",
  },
  {
    id: "mrigashirsha",
    name: "Mrigashirsha",
    translation: "the deer's head",
    shape: "Fold the middle three fingers down and raise the thumb and little finger.",
    meaning: "A deer in the forest. A woman, the cheek, fear, calling the beloved.",
    swara: "Sa'", note: "D5",
  },
];

export const BY_ID = Object.fromEntries(MUDRAS.map((m) => [m.id, m]));
