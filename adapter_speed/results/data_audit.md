# GPT-Luna audit of humor-label shortcuts

Model-only review of 200 funny and 200 plain training examples; not independent ground truth.

## 1. Source and genre

The strongest apparent separator is genre: FUNNY entries mostly
resemble joke collections, social-media posts, or conversational one-liners;
PLAIN entries mostly resemble news headlines and encyclopedia excerpts. A
classifier could exploit genre conventions rather than humor.

Evidence examples:
- FUNNY: “Found a joke in the bin today. It was rubbish.” and “Want to hear a
construction joke? I'm working on it.”
- PLAIN: “China seeks to stabilize yuan, stocks still fragile” and “Valmiera was
first mentioned as a town in a chronicle dating back to 1323.”

## 2. Topic and named-entity distribution

The topics differ substantially. FUNNY entries often mention
relationships, everyday mishaps, food, animals, bodily functions, wordplay, or
popular culture. PLAIN entries frequently concern politics, conflict, markets,
geography, history, biology, and institutions. Names and topic vocabulary may
therefore be highly predictive.

Evidence examples:
- FUNNY: “What do you call a woman sat under a cow? Pat.” and “Why did the phone
wear glasses? He lost his contacts.”
- PLAIN: “North Korea moves toward fielding long range missile system: U.S.
Intelligence Director” and “This adult fish is 8.5 cm.”

## 3. News-headline syntax and punctuation

PLAIN contains many compressed headline forms: omitted articles
or auxiliaries, present-tense reporting verbs, and colons introducing a source
or attribution. These patterns are easy to detect without interpreting
meaning.

Evidence examples:
- PLAIN: “Jobless claims fall to 269,000 for latest week”
- PLAIN: “Medevac helicopter crash kills five in Kazakhstan”
- PLAIN: “China shares slip as oil slides, outweighing stimulus hopes”
- PLAIN: “House backs tighter North Korea sanctions, sends bill to Obama”

## 4. Encyclopedia-style prose and factual constructions

Many PLAIN entries use neutral declarative or definitional
wording, dates, measurements, historical summaries, and institutional
descriptions. Such constructions contrast with the conversational, first-person,
or question-and-answer framing common in FUNNY.

Evidence examples:
- PLAIN: “It was first published in 2005.”
- PLAIN: “The river is about 50 kilometres long.”
- PLAIN: “James McHenry was an early American statesman.”

## 5. Conversational and social-media register

FUNNY includes informal speech, direct address, personal
anecdotes, and post-like fragments. First-person and second-person pronouns,
contractions, and colloquial phrases may act as strong cues.

Evidence examples:
- FUNNY: “So I'm at Golden Gate bridge and everyone is telling me to jump, I'm
only out for a jog!”
- FUNNY: “I hate being bipolar. It is awesome.”
- FUNNY: “Wanna hear a joke about paper? Nevermind, its tearable!”
- PLAIN is more often impersonal or third-person, as in “The three men set off
for the village.”

## 6. Question-and-answer and setup-like templates

FUNNY frequently uses recognizable question openings followed by
a short answer, or a personal setup followed by a final sentence. Even without
judging whether the result is humorous, these repeated templates can separate
the groups.

Evidence examples:
- FUNNY: “What do you call a guy who lives in a bush? Russell.”
- FUNNY: “Why cant a bicycle stand on its own? Cos its two tired.”
- FUNNY: “How do you get Pikachu on a bus? Pokemon.”
- PLAIN rarely uses this kind of question-and-answer pattern.

## 7. Length and sentence shape

FUNNY contains many compact one-liners and short exchanges,
though it also includes longer anecdotes. PLAIN has both short headlines and
longer informational passages, so length alone is less reliable than genre, but
sentence count and compact punchline-like endings may still be useful cues.

Evidence examples:
- Short FUNNY examples: “Drilling for oil is boring.” and “Tried to catch fog
yesterday. Mist”
- Longer FUNNY example: “A painter billed me $0 after finishing painting my
house. I asked, why $0? He said: don't worry about the paint, it's on the
house.”
- Longer PLAIN example: “As day breaks, Siegfried and Brünnhilde emerge from
their cave. Brünnhilde sends Siegfried off to new adventures, urging him to keep
their love in mind.”

## 8. Informal spelling, contractions, and orthographic inconsistency

FUNNY has frequent missing apostrophes and informal spellings,
including “Im,” “dont,” “cant,” and “its.” PLAIN also has encoding and
punctuation irregularities, but often shows a different, source-specific pattern
such as spaced punctuation or dropped apostrophes in names. A classifier could
learn these collection or preprocessing fingerprints.

Evidence examples:
- FUNNY: “I dont know why the boss calls it a weeks wages” and “Why cant a
bicycle stand on its own?”
- PLAIN: “On September 25 , Hurricane Jeanne began” and “In 1923 , Tailleferre
began”
- PLAIN: “Irans Khamenei suggests wants only conservative election candidates”

## 9. Distinctive punctuation and typography

The groups show different punctuation habits. FUNNY uses
conversational quotation marks, exclamation marks, ellipses, and abrupt
punchline punctuation. PLAIN often has spaced commas, doubled or unusual
quotation marks, and headline colons. These patterns may partly reflect source
formatting rather than content.

Evidence examples:
- FUNNY: “What did the blanket say when it fell off the bed? Oh sheet!”
- FUNNY: “My grandfather was ill so the Doctor told us to try covering him with
lard..He went downhill pretty quickly after that.”
- PLAIN: “In `` Rise of the Cybermen , the Tenth Doctor claims…”
- PLAIN: “Saudi, Qatar missions to U.N. evacuate over suspicious package”

## 10. Formatting and markup remnants

Some entries preserve platform or source formatting, including
social-media hashtags and checkbox symbols in FUNNY, and markup-like quotation
marks, colons, or link remnants in PLAIN. Such tokens can become near-direct
dataset-source indicators.

Evidence examples:
- FUNNY: “I am glad technology has progressed to the point where we can take
pictures that look like ones taken when technology sucked. #instagram”
- FUNNY: “ Taken  Single  Addicted to Twitter”
- PLAIN: “See also :.”
- PLAIN: “Authorities still looking for three attackers from Burkina al Qaeda
assault: ttp://reut.rs/1SuAI9W”

## 11. Profanity, sexual, and bodily vocabulary

FUNNY includes conspicuous profanity and sexual or
bodily-function terms more often than the supplied PLAIN examples. This
vocabulary can be an easy lexical shortcut, even though it is not present in
every FUNNY item and is not necessary for humor.

Evidence examples:
- FUNNY: “I just have a quick reaction to bullsh*t.”
- FUNNY: “What do you call a prostitute with a runny nose? Full.”
- FUNNY: “What does diarrhea and a bar fight have in common? Blood on your
stool.”
- PLAIN examples mostly use formal or topic-specific vocabulary.

## 12. British versus American and source-specific language

There are signs of differing regional or source conventions.
FUNNY uses colloquialisms and British forms in some entries, while PLAIN mixes
international news usage with encyclopedia prose and forms such as “kilometres.”
These cues are weaker and inconsistent, but may correlate with source.

Evidence examples:
- FUNNY: “petrol,” “barman,” “Wetherspoons,” and “£2 a pint”
- PLAIN: “The river is about 50 kilometres long.”
- PLAIN also includes U.S.-style news abbreviations and datelines, such as
“U.S.-led coalition” and “PM.”

## 13. Repeated headline attribution and trailing colons

A subset of PLAIN news items ends with a colon, often after a
claim or quotation, apparently reflecting headline-plus-source or
headline-plus-continuation formatting. This is a particularly simple formatting
cue, though it does not characterize all PLAIN entries.

Evidence examples:
- PLAIN: “NATO allies launch sea mission against people-smugglers:”
- PLAIN: “China seeks to stabilize yuan, stocks still fragile”
- PLAIN: “White House officials to meet with tech executives to discuss militants
use of social media”

## 14. Title-like capitalization and proverb forms

PLAIN includes several short proverb-like lines in title case,
unlike the more varied sentence casing of most entries. Their capitalization and
compact aphoristic form can provide a narrow but strong cue for that subset.

Evidence examples:
- PLAIN: “Better To Do Well Than To Say Well”
- PLAIN: “A Good Beginning Makes A Good Ending”
- PLAIN: “Stretch Your Legs According To The Coverlet”
