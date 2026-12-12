# 05 · Semantic Processing in NLP: Word Senses, WordNet and Word Similarity

> **Course:** Introduction to Speech & Natural Language Processing · Dr. Krishnendu Ghosh · IIIT Dharwad
>
> **Deck:** `Lecture 5.pdf`, *Semantic Processing in NLP* (40 slides). **Slide numbers in this note are PDF page numbers** (one slide per page; the deck has no printed slide numbers). The deck has no hyperlinks, either as link annotations or as printed URLs.
>
> **Status:** Based on the slides (no class transcript for this lecture). Sections 2–22 follow the deck in order, except that WordNet (slides 15–16, §10) comes just before slides 13–14 (§11) so that it is defined before similarity is discussed. Sections 13 and 23 cover what the deck needs but does not explain (Wu-Palmer, Leacock-Chodorow, Jiang-Conrath, word sense disambiguation) and are marked 🔴.
>
> **Notebook:** [`code/05_semantic_deep_dive.ipynb`](code/05_semantic_deep_dive.ipynb), Parts A–M. Every number in this note is printed by a cell there (NLTK 3.10, WordNet 3.0, Brown corpus). **Figures:** [`code/figures_05.py`](code/figures_05.py).
>
> **Builds on:** Note 01 §10 (the semantic layer, first-order logic, a first look at WordNet and the Lesk algorithm). This note goes much deeper into **word meaning** and how to **measure** it.
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Words, Lemmas and Senses](#2-words-lemmas-and-senses-)
3. [Homonymy: Homographs and Homophones](#3-homonymy-homographs-and-homophones-)
4. [Why Homonymy Hurts NLP Systems](#4-why-homonymy-hurts-nlp-systems-)
5. [Polysemy](#5-polysemy-)
6. [Metonymy (Systematic Polysemy)](#6-metonymy-systematic-polysemy-)
7. [Synonymy](#7-synonymy-)
8. [Antonymy](#8-antonymy-)
9. [Hyponymy, Hypernymy and Instances](#9-hyponymy-hypernymy-and-instances-)
10. [WordNet 3.0](#10-wordnet-30-)
11. [Word Similarity: Why and How](#11-word-similarity-why-and-how-)
12. [Path-Based Similarity](#12-path-based-similarity-)
13. [Beyond Plain Paths: Wu-Palmer and Leacock-Chodorow](#13-beyond-plain-paths-wu-palmer-and-leacock-chodorow-)
14. [Information Content](#14-information-content-)
15. [Resnik Similarity](#15-resnik-similarity-)
16. [Lin Similarity (and Jiang-Conrath)](#16-lin-similarity-and-jiang-conrath-)
17. [Evaluating Similarity](#17-evaluating-similarity-)
18. [The Distributional Hypothesis](#18-the-distributional-hypothesis-)
19. [The Term-Document Matrix](#19-the-term-document-matrix-)
20. [The Term-Context Matrix](#20-the-term-context-matrix-)
21. [Weighting: tf-idf and PPMI](#21-weighting-tf-idf-and-ppmi-)
22. [Cosine Similarity](#22-cosine-similarity-)
23. [Beyond the Slides: Word Sense Disambiguation](#23-beyond-the-slides-word-sense-disambiguation-)
24. [Thesaurus vs Distributional Methods in One Table](#24-thesaurus-vs-distributional-methods-in-one-table-)
25. [Slide Corrections](#25--slide-corrections)
26. [Real-World Case Studies](#26-real-world-case-studies-)
27. [Common Confusions](#27-️-common-confusions)
28. [Exam / Interview Questions](#28--exam--interview-questions)
29. [Practice Problems](#29--practice-problems)
30. [Cheat Sheet](#30--cheat-sheet)
31. [Go Deeper: Curated Links](#31--go-deeper-curated-links)

---

## 1. Big Picture

Notes 02–04 dealt with the **form** of language: how words are spelled and split (lexical processing), how far apart two spellings are (edit distance), and how words group into phrases (parsing). This lecture turns to **meaning**. Its focus is **lexical semantics**: the meaning of single words and how word meanings relate to each other.

The lecture answers three questions:

1. **How many meanings can one word have, and how are they related?** A word like *bank* can mean a money institution or the side of a river. Words also relate to other words: *car* and *automobile* mean the same, *hot* and *cold* are opposites, *car* is a kind of *vehicle*.
2. **Where are these meanings written down?** In a hand-built dictionary-like network called **WordNet**.
3. **How do we measure how similar two words are?** Either by looking at **where the two words sit in WordNet** (thesaurus-based methods), or by looking at **which words they appear next to in large amounts of text** (distributional methods).

```mermaid
flowchart TD
    A["A word, e.g. bank"] --> B["Senses<br/>(slides 2-6)"]
    B --> B1["Homonymy: unrelated senses"]
    B --> B2["Polysemy: related senses"]
    B --> B3["Metonymy: systematic polysemy"]
    A --> C["Relations between senses<br/>(slides 7-12)"]
    C --> C1["Synonyms, antonyms"]
    C --> C2["Hypernyms / hyponyms, instances"]
    C --> D["WordNet: a network of senses<br/>(slides 15-16)"]
    D --> E["Thesaurus-based similarity<br/>(slides 17-25)"]
    E --> E1["Path length"]
    E --> E2["Information content: Resnik, Lin"]
    A --> F["Distributional similarity<br/>(slides 27-38)"]
    F --> F1["Term-document matrix, tf-idf"]
    F --> F2["Term-context matrix, PPMI"]
    F --> F3["Cosine similarity"]
    E --> G["Evaluation (slides 26, 39)"]
    F --> G
```

> 💡 **The single most important idea:** meaning can be measured in two very different ways. A **thesaurus** (WordNet) says two words are similar if a human put them close together in a family tree of concepts. The **distributional hypothesis** says two words are similar if they keep the same company in text. Everything in this lecture is one of these two ideas.

---

## 2. Words, Lemmas and Senses 🟢

**Slide 1** is the title slide. **Slide 2** introduces the basic vocabulary.

**Intuition.** Open a printed dictionary at *bank*. You see one headword with a numbered list under it: 1. a financial institution; 2. the land along a river; and so on. The headword is the **lemma**; each numbered meaning is a **sense**.

**Definitions.**

- A **wordform** is a word exactly as it appears in text: *banks*, *banked*, *banking*.
- A **lemma** is the dictionary form that all those wordforms share: *bank*. (Lemmatization, Note 02, maps wordforms to lemmas.)
- A **sense** (or **word sense**) is, in the slide's words, "a discrete representation of an aspect of a word's meaning". *Discrete* means the senses are separate, countable items (sense 1, sense 2, …), not a smooth blend.

**The slide's example.** One lemma, two senses:

| Sense | Sentence on slide 2 | Meaning |
|---|---|---|
| 1 | "…a **bank** can hold the investments in a custodial account…" | financial institution |
| 2 | "…as agriculture burgeons on the east **bank** the river will shrink even more" | sloping land beside a river |

(A *custodial account* is an account a bank holds on someone else's behalf; *burgeons* means grows quickly.)

**How many senses does *bank* really have?** WordNet (§10) lists **18**: 10 noun senses and 8 verb senses (notebook Part A). Its first noun sense, bank.n.01, is "sloping land (especially the slope beside a body of water)", and the money sense is a separate synset named depository_financial_institution.n.01: "a financial institution that accepts deposits and channels the money into lending activities".

**Where it is used.** Every system that must pick the intended meaning of a word (search, translation, text-to-speech, question answering) first needs a list of possible senses. That list comes from a sense inventory such as WordNet.

---

## 3. Homonymy: Homographs and Homophones 🟢

**Slide 3.**

**Intuition.** Two different words happen to look or sound the same, like two strangers who share a name. The river *bank* and the money *bank* are not related in meaning; they only share a spelling.

**Definition.** **Homonyms** are words that share a **form** (spelling or sound) but have **unrelated, distinct meanings**. The slide's examples:

- bank₁: financial institution, bank₂: sloping land
- bat₁: club for hitting a ball, bat₂: nocturnal flying mammal (*nocturnal* = active at night)

The subscripts 1 and 2 are a convention for "different lexemes that happen to share a form". A **lexeme** is a pairing of one form with one meaning; bank₁ and bank₂ are two lexemes.

The slide then names two kinds of homonym, depending on *which* form is shared:

| Kind | What is shared | Slide examples | Note |
|---|---|---|---|
| **Homograph** (*graph* = writing) | spelling | bank/bank, bat/bat | Same letters. May or may not sound the same. |
| **Homophone** (*phone* = sound) | pronunciation | write/right, piece/peace | Same sound, different spelling. |

Most homonyms in the slide's first list (bank/bank, bat/bat) are **both**: same spelling *and* same sound. Two edge cases are worth knowing (🟡):

- **Same spelling, different sound:** *bass* (the fish, said like "mass") vs *bass* (the low musical range, said like "base"). These are homographs but **not** homophones. Such pairs are often called **heteronyms**. Slide 4 uses *bass* for exactly this reason.
- **Same sound, different spelling:** write/right, piece/peace, *their/there*. Homophones but not homographs.

```mermaid
flowchart LR
    H["Homonyms<br/>same form, unrelated meanings"] --> G["Homographs<br/>same spelling"]
    H --> P["Homophones<br/>same sound"]
    G --> GP["both: bank/bank, bat/bat"]
    P --> GP
    G --> GO["spelling only: bass (fish) / bass (music)"]
    P --> PO["sound only: write/right, piece/peace"]
```

**Worked example.** Classify each pair.

| Pair | Same spelling? | Same sound? | Unrelated meanings? | Verdict |
|---|---|---|---|---|
| bat (animal) / bat (cricket) | yes | yes | yes | homonym; homograph and homophone |
| piece / peace | no | yes | yes | homophone |
| lead (metal, "led") / lead (to guide, "leed") | yes | no | yes | homograph only (heteronym) |
| bank (money) / bank (building of a bank) | yes | yes | **no**, related | not homonymy: polysemy (§5) |

**Where it is used.** Speech recognition must choose between homophones (*write* vs *right*) from context; text-to-speech must choose between heteronyms (*bass*, *lead*, *read*); search must not mix up homographs. Slide 4 gives these examples.

---

## 4. Why Homonymy Hurts NLP Systems 🟢

**Slide 4** lists three applications where homonyms cause errors.

| Application | Slide example | What goes wrong |
|---|---|---|
| **Information retrieval** (search) | "bat care" | Does the user want care of a cricket bat or care of a pet bat? A search engine that matches the string *bat* returns both. |
| **Machine translation** | bat → Spanish *murciélago* (animal) or *bate* (baseball bat) | Spanish uses two unrelated words. The translator must pick the sense *before* it can pick the Spanish word. |
| **Text-to-speech** (TTS) | bass (stringed instrument) vs bass (fish) | Same spelling, different pronunciation. The TTS system must pick the sense to know how to say the word. |

**The general lesson.** Whenever one input form maps to several meanings, and the *output* depends on the meaning, the system needs **word sense disambiguation** (WSD): choosing the correct sense in context. WSD is not on the slides as a topic, but it appears on slide 26 as a use of word similarity. §23 shows two simple WSD methods.

---

## 5. Polysemy 🟢

**Slide 5.**

**Intuition.** Some words have several meanings that are clearly **connected**. The *bank* you walk into and the *bank* that holds your money are not strangers who share a name; one meaning grew out of the other.

**The slide's example.**

1. "The **bank** was constructed in 1875 out of local red brick." → sense: "the building belonging to a financial institution".
2. "I withdrew the money from the **bank**." → sense: "a financial institution".

Are those the same sense? Not quite: you cannot build an institution out of brick, and you do not withdraw money from bricks. But the two senses are obviously **related**. WordNet agrees: it lists the building separately as bank.n.09, "a building in which the business of banking transacted" (notebook Part B).

**Definition.** A **polysemous** word (*poly* = many, *sem* = meaning) has **several related senses**. The slide adds: "Most non-rare words have multiple meanings." Common words are the most polysemous; in WordNet *head* has 33 noun senses, more than any other noun (notebook Part A).

**Homonymy vs polysemy: the test.** Ask "is there a sensible link between the meanings?"

| | Homonymy | Polysemy |
|---|---|---|
| Meanings | unrelated | related |
| Example | bank (river) / bank (money) | bank (institution) / bank (building) |
| Dictionary practice | usually separate headwords | one headword, numbered senses |
| History | different origins that happen to look alike | one origin, meanings that drifted apart |

In practice the line is fuzzy, and NLP systems such as WordNet simply list all senses side by side without marking which pairs are homonyms and which are polysemes.

---

## 6. Metonymy (Systematic Polysemy) 🟢

**Slide 6.**

**Intuition.** Some kinds of polysemy follow a **rule** that applies to a whole class of words. If you know that *school* can mean the institution or the building, you can guess that *university* and *hospital* can do the same, without being told.

**Definition.** **Metonymy** is using the name of one thing to refer to something closely associated with it. When the same association works for a whole class of words, it is called **systematic polysemy** (or **regular polysemy**). The slide treats the two terms as one topic.

The slide's three systematic patterns:

| Pattern | Sentence using sense A | Sentence using sense B |
|---|---|---|
| **Building ↔ Organization** (school, university, hospital) | "The school burned down" (building) | "The school hired a new teacher" (organization) |
| **Author ↔ Works of author** | "Jane Austen wrote *Emma*" (the person) | "I love Jane Austen" (her novels) |
| **Tree ↔ Fruit** | "Plums have beautiful blossoms" (the tree) | "I ate a preserved plum" (the fruit) |

(The building/organization sentences are added here as examples; the slide lists only the words.)

**WordNet check (notebook Part B).** WordNet lists both sides of each pattern as separate senses:

- school.n.01 "an educational institution" and school.n.02 "a building where young people receive education";
- plum.n.01 "any of several trees producing edible oval fruit…" and plum.n.02 the fruit itself;
- the same holds for an Indian favourite: mango.n.01 "large evergreen tropical tree cultivated for its large oval fruit" and mango.n.02 "large oval tropical fruit…".

**Why it matters for NLP.** Because the pattern is regular, a system can **predict** a missing sense instead of storing every one. It also explains everyday errors: a knowledge-base system that knows "Jane Austen died in 1817" may wrongly answer "Is Jane Austen available as an e-book?" with "No, she is a person", unless it understands the author-for-works pattern.

---

## 7. Synonymy 🟢

**Slides 7–9.**

### 7.1 Definition (slide 7)

**Intuition.** Two words are synonyms if you can swap one for the other and the sentence still says the same thing: "I bought a new **car**" / "I bought a new **automobile**".

**Definition.** Synonyms are words that have the same meaning in some or all contexts. The slide's examples: filbert/hazelnut, couch/sofa, big/large, automobile/car, vomit/throw up, water/H₂O.

The slide gives a strict test: two **lexemes** are synonyms *if they can be substituted for each other in all situations*. If so, they have the same **propositional meaning**. The propositional meaning of a sentence is **the facts it claims about the world**, the part that can be true or false. "The car is red" and "The automobile is red" are true in exactly the same situations, so *car* and *automobile* have the same propositional meaning.

**WordNet check (notebook Part C).** In WordNet two words are synonyms (in some sense) when they share a **synset** (§10). Every pair on the slide does:

| Pair | Shared synset(s) |
|---|---|
| filbert / hazelnut | hazelnut.n.02 |
| couch / sofa | sofa.n.01 |
| big / large | large.a.01, big.s.04, big.s.10, big.s.12, boastfully.r.01 |
| automobile / car | car.n.01 |
| vomit / throw up | vomit.v.01 |
| water / H₂O | water.n.01 |
| brave / courageous | brave.a.01 |

### 7.2 Perfect synonymy is rare (slide 8)

**Intuition.** Even when two words mean the same *facts*, they can feel different. You would say "pass me a glass of **water**" at dinner, not "pass me a glass of **H₂O**".

The slide states that there are **few or no perfect synonyms**. Even if many aspects of meaning are identical, swapping words may not preserve **acceptability**, because words also carry:

| Dimension | Meaning | Example |
|---|---|---|
| **Politeness** | how polite or rude the word is | *vomit* vs *throw up* vs *puke* |
| **Slang** | informal, in-group words | *cops* vs *police officers* |
| **Register** | how formal the situation is | *water* (everyday) vs *H₂O* (chemistry class) |
| **Genre** | the type of text | *brave* (any text) vs *courageous* (more literary, speeches) |

So synonymy is better thought of as a **scale** ("nearly the same meaning") than a yes/no property.

### 7.3 Synonymy is a relation between senses, not words (slide 9)

**The slide's example.**

- "How **big** is that plane?" / "Would I be flying on a **large** or small plane?" → *big* and *large* are interchangeable here.
- "Miss Nelson became a kind of **big** sister to Benjamin." vs "?Miss Nelson became a kind of **large** sister to Benjamin."

The **?** in front of a sentence is a linguists' convention: "this sentence is odd or questionable" (weaker than `*`, which marks an ungrammatical sentence, see Note 04 §2).

**Why the second sentence is odd.** *big* has a sense meaning "older, grown up" (a big sister is an older sister). *large* lacks this sense. So *big* and *large* are synonyms **in one sense** (size), not in every sense.

**WordNet check (notebook Part C).** *big* has 17 synsets and *large* 11, and they share 5. The synset adult.s.01, "(of animals) fully developed", contains *adult, big, full-grown, fully_grown, grown, grownup*, but **not** *large*. This is exactly the slide's point, recorded in data.

> 💡 **Rule:** synonymy, antonymy and hyponymy hold between **senses**, not between whole words. "Is *big* a synonym of *large*?" has the answer "in some senses yes, in others no".

---

## 8. Antonymy 🟢

**Slide 10.**

**Intuition.** Antonyms are opposites: *hot/cold*, *up/down*. The surprising part, which the slide stresses, is that antonyms are **otherwise very similar**. *Hot* and *cold* are both temperatures, both adjectives, used in the same sentences. They differ in **one** feature of meaning only. That is why, as §18 will show, distributional methods often find antonyms "similar": they keep the same company.

**Definition.** Antonyms are senses that are opposites with respect to one feature of meaning. Slide examples: dark/light, short/long, fast/slow, rise/fall, hot/cold, up/down, in/out.

The slide distinguishes kinds of antonym:

| Kind | Meaning | Examples | Test |
|---|---|---|---|
| **Binary opposition** (complementary) | exactly two options, no middle | *alive/dead*, *in/out* | "not alive" = "dead" |
| **Opposite ends of a scale** (gradable) | a scale with values in between | *long/short*, *fast/slow*, *hot/cold* | "not hot" ≠ "cold" (it can be warm); "very hot" makes sense |
| **Reversives** | opposite directions of change or motion | *rise/fall*, *up/down* | one undoes the other |

(*alive/dead* is added as the clearest binary example; the slide's binary/scale bullet lists only long/short and fast/slow, which are scale antonyms.)

**WordNet check (notebook Part D).** WordNet stores antonymy between **lemmas** (a word in one particular sense), not whole synsets. It records dark/light, short/long, fast/slow, hot/cold and up/down. For *rise/fall* it links the **noun** senses (rise.n.01 ↔ fall.n.06), while the verb rise.v.01 has the antonym *fall* via the synset descend.v.01. WordNet records **no** antonym link between *in* and *out*. A hand-built resource is only as complete as its builders made it.

---

## 9. Hyponymy, Hypernymy and Instances 🟢

### 9.1 Hyponym and hypernym (slide 11)

**Intuition.** Think of a family tree for things. *Vehicle* is a parent; *car*, *bus* and *bicycle* are its children. Every car **is a** vehicle, but not every vehicle is a car.

**Definition.**

- One sense is a **hyponym** of another if it is **more specific**, denoting a **subclass** of the other (*hypo* = under). *car* is a hyponym of *vehicle*; *mango* is a hyponym of *fruit*.
- Conversely, the more general sense is a **hypernym** or **superordinate** (*hyper* = over; the slide's mnemonic: "hyper is super"). *vehicle* is a hypernym of *car*; *fruit* is a hypernym of *mango*.

| Superordinate / hypernym | vehicle | fruit | furniture |
|---|---|---|---|
| **Subordinate / hyponym** | car | mango | chair |

The relation is often called **IS-A**: "a car IS-A vehicle". It is **transitive**: if a car is a motor vehicle and a motor vehicle is a vehicle, then a car is a vehicle.

**Test.** "Every X is a Y, but not every Y is an X" ⇒ X is a hyponym of Y. Every mango is a fruit; not every fruit is a mango. ✓

**WordNet check (notebook Part E).** WordNet's real chains are longer than the slide's two-level table:

- car.n.01 → motor_vehicle.n.01 → self-propelled_vehicle.n.01 → wheeled_vehicle.n.01 → … reaching vehicle.n.01 on one of its two paths (the other goes via container.n.01);
- chair.n.01 → seat.n.03 → furniture.n.01 (so chair is a hyponym of furniture, two levels down);
- mango.n.02 (the fruit) → edible_fruit.n.01 → fruit.n.01 on one path, and → edible_fruit.n.01 → produce.n.01 → food.n.02 on the other.

So in WordNet one synset can have **more than one parent**. The hierarchy is not strictly a tree; it is a **directed acyclic graph** (DAG): arrows point upward and never loop.

### 9.2 Classes and instances (slide 12)

**Intuition.** *City* is a category; *San Francisco* (or *Hubballi*) is one particular member. "Hubballi is a city" is a different kind of statement from "a city is a municipality".

**Definition.**

- A **class** is a general concept that can have many members: *city*.
- An **instance** is an individual, usually a **proper noun** naming a unique entity: *San Francisco*.
- "San Francisco is an **instance** of city"; "city is a **hyponym** of municipality … location …".

**WordNet check (notebook Part E).** san_francisco.n.01 has **no** ordinary hypernyms; it has two **instance hypernyms**: city.n.01 and port_of_entry.n.01. And city.n.01 → municipality.n.01 → … → region.n.03 → location.n.01, as the slide says.

**Why it matters.** Similarity measures (§12–16) walk the IS-A links. Knowledge graphs and question answering need the class/instance split: "How many cities are there in Karnataka?" counts instances, while "What is a city?" asks about the class.

---

## 10. WordNet 3.0 🟢

**Slides 15–16** are screenshots of the WordNet 3.0 web interface.

**Intuition.** WordNet is a dictionary turned into a network. A normal dictionary lists words alphabetically; WordNet groups words that mean the same thing into a set, writes one definition for the set, and draws arrows between sets (IS-A, opposite-of, part-of).

**Definitions.**

- **WordNet**: a large, hand-built lexical database of English, created at Princeton University. It covers nouns, verbs, adjectives and adverbs (not function words like *the*, *of*).
- **Synset** (synonym set): the set of words (lemmas) that express **one** concept. A synset *is* the sense. Example: {bass, bass voice, basso} is one synset.
- **Gloss**: the short definition attached to a synset, e.g. "(the lowest adult male singing voice)".
- **Synset name in NLTK:** `lemma.pos.nn`, e.g. `bass.n.03` = the 3rd noun synset listed for *bass*. POS codes: `n` noun, `v` verb, `a` adjective, `s` satellite adjective (an adjective listed next to a head adjective), `r` adverb.

**Size (notebook Part A).** WordNet 3.0 in NLTK has 117,798 noun lemmas, 11,529 verb lemmas, 21,479 adjective lemmas and 4,481 adverb lemmas, grouped into 117,659 synsets (82,115 noun, 13,767 verb, 18,156 adjective including satellites, 3,621 adverb).

### 10.1 Slide 15: the senses of *bass*

The slide shows **8 noun senses and 1 adjective sense**. NLTK returns exactly these 9 synsets (notebook Part A):

| NLTK name | Gloss | Group |
|---|---|---|
| bass.n.01 | the lowest part of the musical range | music |
| bass.n.02 | the lowest part in polyphonic music | music |
| bass.n.03 | an adult male singer with the lowest voice | person |
| sea_bass.n.01 | the lean flesh of a saltwater fish of the family Serranidae | food |
| freshwater_bass.n.01 | any of various North American freshwater fish with lean flesh | food |
| bass.n.06 | the lowest adult male singing voice | music |
| bass.n.07 | the member with the lowest range of a family of musical instruments | music |
| bass.n.08 | nontechnical name for any of numerous edible marine and freshwater spiny-finned fishes | fish |
| bass.s.01 | having or denoting a low vocal or instrumental range | adjective |

Notice how fine-grained WordNet is: bass.n.01, bass.n.02 and bass.n.06 are all "low music", differing only slightly. This **fine granularity** is a known difficulty for WSD (§23): even humans disagree about which of such close senses is meant.

### 10.2 Slide 16: the hypernym chain of bass.n.03

The slide shows WordNet's "inherited hypernym" view for *bass, basso* (the singer), each line one step more general:

bass → singer → musician → performer → entertainer → person → organism → living thing → whole → object → physical entity → entity

That is 12 synsets, entity at the top. NLTK gives exactly this chain, **plus a second, shorter one** (notebook Part E): person.n.01 also has the hypernym causal_agent.n.01 ("any entity that produces an effect"), which goes straight up to physical_entity.n.01. So bass.n.03 has **two** hypernym paths, of 12 and 9 synsets. The slide shows only the longer one.

![The two hypernym paths of bass.n.03 in WordNet 3.0](images/05_bass_hypernym_paths.png)

> ⚠️ This matters for similarity measures: "the" path from a synset to the root is not unique. Measures that use depth (Wu-Palmer, §13) must choose which path to count. NLTK's `wup_similarity` takes the **longest** root path for the LCS, then adds the **shortest** distance from each concept down to that LCS.

---

## 11. Word Similarity: Why and How 🟢

### 11.1 Why (slide 13)

**Intuition.** Many tasks become easier if the computer knows that *car* and *automobile*, or *doctor* and *physician*, mean nearly the same.

Slide 13's list, with what similarity does in each:

| Application | What similarity buys |
|---|---|
| Information retrieval | match a query for *car* with a document about *automobiles* |
| Question answering | match "Who wrote X?" with a passage saying "X's author is…" |
| Machine translation | evaluate a translation that uses a synonym of the reference word |
| Natural language generation | vary word choice without changing meaning |
| Language modeling | share statistics between similar words (*Monday*/*Tuesday*) |
| Automatic essay grading | credit an answer that uses different words with the same meaning |
| Plagiarism detection | catch copied text with words swapped for synonyms |
| Document clustering | group documents about the same topic even if they use different words |

**Similarity vs relatedness (🟡).** *car* and *bicycle* are **similar** (both vehicles). *car* and *petrol* are **related** (they occur together) but not similar (a car is not a kind of fuel). Thesaurus methods mostly measure similarity; distributional methods often measure relatedness. The SimLex-999 dataset (§31) was built to tell the two apart.

### 11.2 Two classes of algorithm (slide 14)

| Class | Question it asks | Data it needs | Sections |
|---|---|---|---|
| **Thesaurus-based** | Are the words "nearby" in the hypernym hierarchy? Do their glosses (definitions) look alike? | a thesaurus such as WordNet | §12–16 |
| **Distributional** | Do the words appear in similar contexts? | a large text corpus | §18–22 |

(A **thesaurus** here means any hand-built resource that groups and links words by meaning, WordNet being the standard one.)

---

## 12. Path-Based Similarity 🟢

**Slides 17–19.**

### 12.1 The idea (slide 17)

**Intuition.** In a family tree, siblings are closer than cousins, and cousins are closer than strangers. In the IS-A hierarchy, two concepts are similar if you can get from one to the other in **few steps**.

Slide 17 shows a small piece of the hierarchy (redrawn below) with dotted arrows labelled 2, 3, 6 and 8 from *nickel* to *coin*, *dime*, *money* and *Richter scale*. Those labels are **pathlen** values (defined next): the further the target, the bigger the number.

![The slide 17/19 hierarchy with path lengths](images/05_path_toy_tree.png)

Two terms used throughout:

- **Concept** = a sense = a synset = a node in the hierarchy. The measures in §12–16 compare **concepts**, written c₁ and c₂.
- **Edge** = one IS-A link between a node and its parent.

The slide says "concepts have path 1 to themselves". That fixes the counting convention below.

### 12.2 The formulas (slide 18)

```math
\text{pathlen}(c_1, c_2) = 1 + \text{(number of edges in the shortest path between } c_1 \text{ and } c_2\text{ in the hypernym graph)}
```

```math
\text{sim}_{\text{path}}(c_1, c_2) = \frac{1}{\text{pathlen}(c_1, c_2)}
```

- The "+1" makes pathlen(c, c) = 1 (zero edges), so sim(c, c) = 1/1 = **1**: identical concepts get the top score.
- Longer paths give smaller scores, approaching 0 but never reaching it (as long as a path exists).
- So **sim_path lies in (0, 1]**. Slide 18 prints "ranges from 0 to 1 (identity)" directly under the pathlen bullet, but it describes sim_path; pathlen itself is 1, 2, 3, … (see §25).

**From concepts to words.** Words have several senses. To compare two **words**, slide 18 takes the **best** pair of senses:

```math
\text{wordsim}(w_1, w_2) = \max_{c_1 \in \text{senses}(w_1),\ c_2 \in \text{senses}(w_2)} \text{sim}(c_1, c_2)
```

Here senses(w) is the set of concepts (synsets) the word w can mean, and sim is any concept similarity (path or the later ones). Taking the max assumes that, when people compare two words, they think of the senses that make them most alike (comparing *bass* and *trout*, you think of the fish).

### 12.3 Worked example: the slide's five pairs (slide 19)

Path = list of nodes walked; edges = number of steps.

| Pair | Shortest path | Edges | pathlen | sim_path |
|---|---|---|---|---|
| nickel, coin | nickel → coin | 1 | 2 | 1/2 = **0.5** |
| fund, budget | budget → fund | 1 | 2 | 1/2 = **0.5** |
| nickel, currency | nickel → coin → coinage → currency | 3 | 4 | 1/4 = **0.25** |
| nickel, money | nickel → coin → coinage → currency → medium of exchange → money | 5 | 6 | 1/6 = **0.167** |
| coinage, Richter scale | coinage → currency → medium of exchange → standard → scale → Richter scale | 5 | 6 | 1/6 = **0.167** |

The slide rounds 1/6 to ".17". Two extra pairs from the arrows on slide 17: nickel, dime: nickel → coin → dime, 2 edges, pathlen **3**, sim 1/3 = 0.333; nickel, Richter scale: 7 edges, pathlen **8**, sim 1/8 = 0.125.

**Sanity check in real WordNet (notebook Part F).** This little tree is not invented: it is a real piece of WordNet 3.0. NLTK finds the chain standard.n.01 → medium_of_exchange.n.01 → currency.n.01 → coinage.n.01 → coin.n.01 → nickel.n.02, and standard.n.01 → scale.n.01 → richter_scale.n.01, and `path_similarity` returns exactly **0.5, 0.5, 0.25, 0.1667, 0.1667** for the five slide pairs (using nickel.n.02, the coin; money.n.01; fund.n.01; budget.n.01).

**wordsim in action.** *nickel* has 3 noun senses (the metal, the coin, slang for five dollars of a drug) and *money* has 3. The best pair is not nickel.n.02/money.n.01 (0.1667) but nickel.n.02/money.n.03 "the official currency issued by a government", which sits directly under currency: 4 edges, so **wordsim_path(nickel, money) = 1/5 = 0.2** (notebook Part F).

### 12.4 The weakness of plain path length

Every edge counts as 1, but edges are not equally "long" in meaning:

- Near the top, one edge can jump a huge distance in meaning (entity → abstraction).
- Near the bottom, one edge is a tiny step (coin → nickel).

Example from real WordNet (notebook Part F): dog/cat, car/bicycle and hill/coast all have 4 edges between them and all get sim_path = **0.2**, although dog/cat feel much closer than hill/coast. The next three sections fix this: by also using **depth** (§13) or **corpus probabilities** (§14–16).

---

## 13. Beyond Plain Paths: Wu-Palmer and Leacock-Chodorow 🔴

These two measures are not on the slides but are standard (NLTK implements both) and are often asked in interviews.

### 13.1 Wu-Palmer (WUP)

**Intuition.** Two concepts that meet **deep** in the tree (their common ancestor is very specific) are more similar than two that meet near the top, even at the same path length.

**Definition.** Let the **lowest common subsumer** LCS(c₁, c₂) be the most specific node that is an ancestor of both (§14 defines it formally). Let depth(c) be the number of nodes from the root down to c, counting the root as depth 1. Then

```math
\text{sim}_{\text{WUP}}(c_1, c_2) = \frac{2 \cdot \text{depth}(\text{LCS}(c_1, c_2))}{\text{depth}(c_1) + \text{depth}(c_2)}
```

It is 1 for identical concepts and falls towards 0 as the LCS moves towards the root.

**Worked example on the slide tree** (standard has depth 1, medium of exchange 2, currency 3, coinage 4, coin 5, nickel and dime 6, money 3):

- nickel, dime: LCS = coin (depth 5). WUP = 2·5 / (6 + 6) = 10/12 = **0.833**.
- nickel, money: LCS = medium of exchange (depth 2). WUP = 2·2 / (6 + 3) = 4/9 = **0.444**.

**In real WordNet the numbers are higher** (notebook Part G): above *standard*, WordNet adds four more levels (entity → abstraction → measure → system_of_measurement → standard), so every depth grows by 4. For nickel, money: depth(LCS) = 6, depth(nickel) = 10, depth(money) = 7, so WUP = 12/17 = **0.706**, matching NLTK's `wup_similarity`. WUP depends on how deep the whole hierarchy is, not just on the local tree.

### 13.2 Leacock-Chodorow (LCH)

**Definition.** With D the maximum depth of the taxonomy (19 for WordNet 3.0 nouns in NLTK),

```math
\text{sim}_{\text{LCH}}(c_1, c_2) = -\log \frac{\text{pathlen}(c_1, c_2)}{2D}
```

(natural log). It is path length again, but on a log scale and normalised by the taxonomy's size. It is **not** limited to [0, 1].

**Worked example** (notebook Part G): nickel, coin has pathlen 2, so LCH = −ln(2/38) = ln 19 = **2.944**; nickel, currency has pathlen 4, LCH = −ln(4/38) = **2.251**. Both match NLTK.

---

## 14. Information Content 🟡

**Slides 20–23.**

### 14.1 The idea of P(c) (slide 20)

**Intuition.** Pick a random noun from a newspaper. How likely is it to be "some kind of **entity**"? Certain: every noun is. How likely to be "some kind of **coast**"? Very unlikely. A concept that almost every word belongs to tells you almost nothing; a rare, specific concept tells you a lot. This "how much it tells you" is called **information content**.

**Definition (slide 20).** P(c) is **the probability that a randomly selected word in a corpus is an instance of concept c**.

- A **corpus** is a large collection of text used for counting (here, the Brown corpus: about one million words of American English from 1961, available in NLTK).
- For each concept c, imagine a yes/no coin flip for every noun observed: the noun is a member of c with probability P(c), not a member with probability 1 − P(c). (This is a **random variable** per concept, a quantity whose value is decided by chance.)
- **All words are members of the root node** (entity), so **P(root) = 1**.
- The lower a node is in the hierarchy, the lower its probability. A child can never be more probable than its parent, because every member of the child is also a member of the parent.

### 14.2 Counting P(c) (slides 21–22)

**Slide 22's rule.** Each occurrence of a word counts towards **its own concept and every concept above it**. An instance of *hill* counts toward *natural elevation*, *geological formation*, … up to *entity*. Let words(c) be the set of all words below node c (the slide writes "children", but it means all descendants, as its own example shows). Then

```math
P(c) = \frac{\sum_{w \in \text{words}(c)} \text{count}(w)}{N}
```

where count(w) is how many times word w occurs in the corpus and N is the total number of nouns counted.

The slide's sets:

- words(geological formation) = {hill, ridge, grotto, coast, cave, shore, natural elevation}
- words(natural elevation) = {hill, ridge}

**Worked example (toy counts, notebook Part H2).** Suppose a corpus has N = 1000 nouns, with hill 6, ridge 2, grotto 1, coast 5, cave 4, shore 2 and "natural elevation" 0 times.

- P(natural elevation) = (6 + 2) / 1000 = **0.008**
- P(geological formation) = (6 + 2 + 1 + 5 + 4 + 2 + 0) / 1000 = 20/1000 = **0.02**

As expected, the parent (0.02) is more probable than its child (0.008).

**Slide 21's tree.** The slide shows a real version (from Lin, 1998) with probabilities attached:

![Slide 21's tree with P(c) and IC in bits](images/05_ic_tree.png)

### 14.3 Information content (slide 23)

```math
\text{IC}(c) = -\log P(c)
```

- **Why the minus sign?** P(c) ≤ 1, so log P(c) ≤ 0; the minus sign makes IC positive.
- **Why a log?** It turns "rare" into "large": P = 1 gives IC = 0 (no information), P = 1/2 gives 1 bit, P = 1/1024 gives 10 bits. Each halving of probability adds one unit.
- **Which base?** The slides do not say. With log₂ the unit is **bits**; with the natural log (ln) it is **nats**. Ratios such as Lin's (§16) do not depend on the base; Resnik's raw value (§15) does. This note uses bits for the slide tree; NLTK uses natural log.

**Worked example (slide 21 values, notebook Part H1).**

| Concept | P(c) | IC = −log₂ P(c) |
|---|---|---|
| entity | 0.395 | 1.340 bits |
| inanimate-object | 0.167 | 2.582 |
| natural-object | 0.0163 | 5.939 |
| geological-formation | 0.00176 | **9.150** |
| natural-elevation | 0.000113 | 13.111 |
| shore | 0.0000836 | 13.546 |
| hill | 0.0000189 | 15.691 |
| coast | 0.0000216 | 15.499 |

Step for one row: −log₂(0.00176) = −ln(0.00176) / ln 2 = 6.342 / 0.6931 = **9.150 bits**.

### 14.4 The lowest common subsumer (slide 23)

**Definition.** A node **subsumes** c if it is c or an ancestor of c ("c IS-A that node"). The **lowest common subsumer** LCS(c₁, c₂) is **the most informative (lowest) node that subsumes both c₁ and c₂**. Resnik calls it the **most informative subsumer** (MIS); slide 24 writes "MIS/LCS".

In slide 21's tree: LCS(hill, coast) = geological-formation; LCS(hill, natural-elevation) = natural-elevation itself; LCS(shore, coast) = shore.

---

## 15. Resnik Similarity 🟡

**Slide 24.**

**Intuition.** Two things are similar to the extent that they **share information**. A hill and a coast share the fact "both are geological formations". How informative is that shared fact? That is exactly IC(geological formation).

**Definition (Resnik, 1995).**

```math
\text{sim}_{\text{Resnik}}(c_1, c_2) = -\log P(\text{LCS}(c_1, c_2)) = \text{IC}(\text{LCS}(c_1, c_2))
```

**Worked example (slide 21 tree).** LCS(hill, coast) = geological-formation, P = 0.00176. So sim_Resnik(hill, coast) = −log₂ 0.00176 = **9.150 bits**. And sim_Resnik(hill, natural-elevation) = IC(natural-elevation) = **13.111 bits**: higher, because they share a more specific (rarer) ancestor.

**Properties to remember.**

- Higher = more similar, but there is **no upper limit of 1**: the value is in bits (or nats).
- It **ignores the concepts themselves**: hill/coast and natural-elevation/shore get the **same** score 9.150, because both pairs have LCS geological-formation. Any two concepts below the same LCS look equally similar. Lin's measure (§16) fixes this.

**Real WordNet with Brown counts (notebook Part H3).** Building IC from the Brown corpus (`wn.ic(brown)`, natural log, add-one smoothing) gives Resnik(nickel, coin) = **7.361**, Resnik(nickel, money) = **6.187** (LCS medium_of_exchange), Resnik(hill, coast) = **5.983** (LCS geological_formation).

---

## 16. Lin Similarity (and Jiang-Conrath) 🟡

**Slide 25.**

### 16.1 Lin's intuition

Dekang Lin's point: similarity is not only **what A and B have in common**, but also **how much they differ**.

- **Commonality:** the more A and B have in common, the more similar they are. Measured as IC(common(A, B)).
- **Difference:** the more differences between A and B, the less similar. Measured as IC(description(A, B)) − IC(common(A, B)), where description(A, B) is everything needed to describe both A and B fully.

### 16.2 The formula (not printed on the slide)

Lin's similarity is the **fraction** of the total information that is shared:

```math
\text{sim}_{\text{Lin}}(A, B) = \frac{\text{IC}(\text{common}(A, B))}{\text{IC}(\text{description}(A, B))}
```

In WordNet the common part is the LCS, and fully describing both concepts takes IC(c₁) + IC(c₂) (the shared part is counted once from each side, hence the 2 on top):

```math
\text{sim}_{\text{Lin}}(c_1, c_2) = \frac{2 \cdot \text{IC}(\text{LCS}(c_1, c_2))}{\text{IC}(c_1) + \text{IC}(c_2)} = \frac{2 \log P(\text{LCS}(c_1, c_2))}{\log P(c_1) + \log P(c_2)}
```

It lies in [0, 1], equals 1 for identical concepts, and does not depend on the log base.

**Worked example (slide 21 tree).** hill vs coast:

1. IC(LCS) = IC(geological-formation) = 9.150 bits, so the numerator is 2 × 9.150 = 18.300.
2. IC(hill) + IC(coast) = 15.691 + 15.499 = 31.190.
3. sim_Lin = 18.300 / 31.190 = **0.587**.

(J&M's textbook rounds this to 0.59.) Now Lin separates the pairs that Resnik could not: hill/shore = 18.300 / (15.691 + 13.546) = **0.626**, hill/natural-elevation = 2 × 13.111 / (15.691 + 13.111) = **0.910**, shore/coast = **0.933** (notebook Part H1).

**Real WordNet (notebook Part H3).** For nickel.n.02 vs coin.n.01: IC(nickel) = 11.593, IC(coin) = 7.361, LCS = coin itself. Lin = 2 × 7.361 / (11.593 + 7.361) = 14.722 / 18.954 = **0.777**.

![Path, Wu-Palmer and Lin on the slide pairs](images/05_similarity_measures.png)

The figure shows why the choice of measure matters: path similarity is harsh (0.17 for nickel-money), Wu-Palmer is generous (0.71), Lin is in between (0.65). They usually **rank** pairs in a similar order, and ranking is what evaluation checks (§17).

### 16.3 🔴 Jiang-Conrath (JCN)

A close relative of Lin that turns the "difference" into a **distance**:

```math
\text{dist}_{\text{JCN}}(c_1, c_2) = \text{IC}(c_1) + \text{IC}(c_2) - 2 \cdot \text{IC}(\text{LCS}(c_1, c_2)), \qquad \text{sim}_{\text{JCN}} = \frac{1}{\text{dist}_{\text{JCN}}}
```

Slide 21 tree, hill vs coast (four decimals, to avoid rounding drift): dist = 15.6913 + 15.4986 − 2 × 9.1502 = 31.1899 − 18.3004 = **12.889 bits**, so sim_JCN = 1/12.889 = **0.0776**. Note that dist_JCN is exactly the denominator of Lin minus its numerator, the "difference" of §16.1.

---

## 17. Evaluating Similarity 🟢

**Slides 26 and 39** (slide 39 repeats slide 26 in shorter form).

**Intuition.** How do you know a similarity measure is good? Either compare it directly with what people think (**intrinsic**), or plug it into a real task and see if the task improves (**extrinsic**).

| Type | Method | Slide examples |
|---|---|---|
| **Intrinsic** | correlation between the algorithm's scores and **human** word-similarity ratings | — |
| **Extrinsic** (task-based, end-to-end) | measure performance of a real task that uses the similarity | malapropism / spelling-error detection, WSD, essay grading, TOEFL vocabulary tests |

**Malapropism** is using a wrong real word that sounds or looks like the right one: "dancing a **flamingo**" for *flamenco*. A spell checker cannot catch it (*flamingo* is a correct word), but a similarity measure can notice that *flamingo* is unrelated to every other word in the sentence while *flamenco* fits.

### 17.1 The TOEFL item on slide 26

"**Levied** is closest in meaning to: imposed, believed, requested, correlated." (TOEFL is the Test of English as a Foreign Language.)

A similarity method answers by picking the option with the highest wordsim to *levied*. With WordNet path similarity over verb senses (notebook Part I):

| Option | Best senses | wordsim_path |
|---|---|---|
| **imposed** | levy.v.01 = {levy, impose} "impose and collect" | **1.0** (same synset) |
| believed | levy.v.01 vs think.v.01 | 0.143 |
| requested | levy.v.01 vs request.v.01 | 0.111 |
| correlated | levy.v.01 vs correlate.v.01 | 0.143 |

Answer: **imposed** ✓.

### 17.2 Worked example: intrinsic evaluation with Spearman correlation

Human ratings are usually compared with the algorithm using **Spearman's rank correlation ρ** (rho): it checks whether the two lists put the pairs in the **same order**, ignoring the exact numbers. With n pairs and d = (human rank − algorithm rank) for each pair,

```math
\rho = 1 - \frac{6 \sum d^2}{n(n^2 - 1)}
```

ρ = 1 means identical order, 0 no relation, −1 reversed order.

Five pairs with **made-up practice ratings** (0–10) and real WordNet Wu-Palmer wordsim (notebook Part I):

| Pair | Human rating | Human rank | WUP | WUP rank | d | d² |
|---|---|---|---|---|---|---|
| car, automobile | 9.5 | 1 | 1.000 | 1 | 0 | 0 |
| coin, money | 7.0 | 2 | 0.824 | 3 | −1 | 1 |
| dog, cat | 6.5 | 3 | 0.857 | 2 | +1 | 1 |
| hill, coast | 4.0 | 4 | 0.667 | 4 | 0 | 0 |
| cup, idea | 0.5 | 5 | 0.400 | 5 | 0 | 0 |

Σd² = 2, n = 5: ρ = 1 − (6 × 2) / (5 × 24) = 1 − 12/120 = **0.9**. scipy's `spearmanr` agrees.

Real benchmarks work the same way with hundreds of pairs rated by many people (RG-65, WordSim-353, SimLex-999). Resnik (1995) reported **r = 0.79** for his measure against human judgments, versus **0.66** for plain edge counting, with an upper bound of **0.90** for humans doing the same task (§26).

---

## 18. The Distributional Hypothesis 🟢

**Slide 27** starts the second half of the lecture.

**Intuition.** You meet a word you have never seen: "We had **tezgüino** at the party; everybody got drunk; tezgüino is made from corn." Without a dictionary you already know it is an alcoholic drink, because of the words around it. Meaning can be read off **context**.

**The two famous quotations on the slide.**

- **Zellig Harris (1954):** "*oculist* and *eye-doctor* … occur in almost the same environments. … If A and B have almost identical environments we say that they are synonyms."
- **J. R. Firth (1957):** "You shall know a word by the company it keeps!"

**The algorithmic intuition:** **two words are similar if they have similar word contexts.**

The slide also calls these **vector-space models of meaning**: each word becomes a list of numbers (a **vector**), and similar words get similar vectors (§19–22).

**Precision and recall (slide 27's claim).** Compared with hand-built thesauri, distributional methods "offer much higher recall … although they tend to have lower precision".

- **Recall** here = how many of the truly similar word pairs the method finds. A corpus contains millions of words, slang and new terms that no thesaurus lists, so coverage is huge.
- **Precision** = how many of the pairs it calls similar really are similar. Words with similar contexts are sometimes only *related* (*car*/*petrol*) or even **opposite** (*hot*/*cold* appear in the same sentences, §8), so some found pairs are wrong.

---

## 19. The Term-Document Matrix 🟢

**Slides 28–31.**

### 19.1 Building it (slide 28)

**Definition.** A **term-document matrix** has one **row per word** (term) and one **column per document**. Each cell holds tf_{t,d}, the **term frequency**: how many times term t occurs in document d.

The slide's matrix, counts from four Shakespeare plays:

| | As You Like It | Twelfth Night | Julius Caesar | Henry V |
|---|---|---|---|---|
| **battle** | 1 | 1 | 8 | 15 |
| **soldier** | 2 | 2 | 12 | 36 |
| **fool** | 37 | 58 | 1 | 5 |
| **clown** | 6 | 117 | 0 | 0 |

Each **document** is a **column**, a count vector in ℕ^V: V is the vocabulary size (number of rows), and ℕ is the set of natural numbers {0, 1, 2, …} because counts are whole numbers. *As You Like It* = (1, 2, 37, 6).

### 19.2 Similar documents (slide 29)

**Two documents are similar if their vectors are similar.** Slide 29 boxes *Julius Caesar* (8, 12, 1, 0) and *Henry V* (15, 36, 5, 0): both are war plays, lots of *battle* and *soldier*, few *fools*. The two comedies (*As You Like It*, *Twelfth Night*) have many *fools* and *clowns*.

![Plays as vectors and word-word cosines](images/05_term_doc_space.png)

The left panel plots each play using only two of its four numbers (battle, fool): the comedies point up, the histories point right. "Similar vectors" means "pointing in a similar **direction**". §22 turns that into a number (cosine); computed on all four dimensions (notebook Part J), cos(Julius Caesar, Henry V) = **0.980** and cos(As You Like It, Twelfth Night) = **0.582**, while comedy-vs-history pairs score between 0.048 and 0.184.

### 19.3 Words as vectors (slides 30–31)

Read the same matrix by **rows**. Each word is a count vector in ℕ^D, where D is the number of documents: *fool* = (37, 58, 1, 5).

**Two words are similar if their vectors are similar** (slide 31 boxes *fool* and *clown*). Both rows are big in the comedies and small in the histories. Cosines (notebook Part J, right panel above): fool/clown = **0.867**, battle/soldier = **0.986**, while fool/battle = 0.151 and clown/battle = 0.062.

---

## 20. The Term-Context Matrix 🟢

**Slides 32–34.**

**Why change?** A whole document is a very wide "context": every word in a play counts as co-occurring with *fool*. Meaning is better captured by the **nearby** words.

**Definition (slide 32).** A **term-context matrix** (also called word-word or co-occurrence matrix) has one row per target word and one column per **context word**. Each cell counts how often the context word appears **near** the target word, where "near" is a smaller context:

- a paragraph, or
- a **window** of words around the target (the slide says 10 words, e.g. ±5 on each side).

A word is now defined by a vector over **counts of context words**.

**Slide 33: four short Brown-corpus snippets**, one per target word. The title's "20 words" means the **context**: 10 words on each side of the target, with the target itself not counted. The first three snippets are exactly 10 + target + 10 = 21 words; the fourth has 11 words after *information*, so 22 (notebook Part K):

| Target | Snippet (context words in the window) |
|---|---|
| apricot | "equal amount of **sugar**, a sliced lemon, a tablespoonful of **apricot** preserve or jam, a **pinch** each of clove and nutmeg," |
| pineapple | "on board for their enjoyment. Cautiously she sampled her first **pineapple** and another fruit whose taste she likened to that of" |
| digital | "of a recursive type well suited to programming on the **digital** **computer**. In finding the optimal R-stage policy from that of" |
| information | "substantially affect commerce, for the purpose of gathering **data** and **information** necessary for the study authorized in the first section of this" |

**Slide 34's matrix** (counts gathered over the whole Brown corpus, only 6 of the context columns shown):

| | aardvark | computer | data | pinch | result | sugar |
|---|---|---|---|---|---|---|
| **apricot** | 0 | 0 | 0 | 1 | 0 | 1 |
| **pineapple** | 0 | 0 | 0 | 1 | 0 | 1 |
| **digital** | 0 | 2 | 1 | 0 | 1 | 0 |
| **information** | 0 | 1 | 6 | 0 | 4 | 0 |

**Two words are similar in meaning if their context vectors are similar.** apricot and pineapple have **identical** rows (cosine = **1.0**), because both appear near *pinch* and *sugar*. digital and information share computer/data/result (raw-count cosine = **0.673**). The fruits and the computing words share nothing (cosine **0**). Notebook Part K.

**Note the zeros.** Real term-context matrices are huge (tens of thousands of columns) and almost all zeros: *aardvark* never appears near any of these words. Such a matrix is called **sparse**.

---

## 21. Weighting: tf-idf and PPMI 🟡

**Slides 35–36.**

**Why weight at all?** Raw counts are dominated by frequent, uninformative words. *the* and *of* appear near every word, so with raw counts every word looks similar to every other. Slide 35: for the term-document matrix use **tf-idf**; for the term-context matrix, **PPMI** is common.

### 21.1 tf-idf (term-document matrix)

**Intuition.** A word is important for a document if it is **frequent in that document** (tf) but **rare across documents** (idf). *the* is frequent everywhere, so it is not distinctive.

**Definition** (the version in Jurafsky & Martin; the slide only names tf-idf):

```math
\text{tf}_{t,d} = \begin{cases} 1 + \log_{10} \text{count}(t, d) & \text{if count}(t,d) > 0 \\ 0 & \text{otherwise} \end{cases}
\qquad
\text{idf}_t = \log_{10} \frac{N}{\text{df}_t}
\qquad
w_{t,d} = \text{tf}_{t,d} \times \text{idf}_t
```

N is the number of documents and df_t (**document frequency**) is the number of documents containing t.

**Worked example on the Shakespeare matrix (notebook Part J).** N = 4.

- battle, soldier and fool each occur in **all 4** plays: df = 4, idf = log₁₀(4/4) = log₁₀ 1 = **0**. Their tf-idf is 0 everywhere.
- clown occurs in 2 plays: df = 2, idf = log₁₀(4/2) = log₁₀ 2 = **0.301**.
- clown in *Twelfth Night*: tf = 1 + log₁₀ 117 = 1 + 2.068 = 3.068, so w = 3.068 × 0.301 = **0.924**.
- clown in *As You Like It*: tf = 1 + log₁₀ 6 = 1.778, so w = 1.778 × 0.301 = **0.535**.

With only 4 documents, idf wipes out three of the four words. That is idf working as designed: a word that appears in **every** document cannot help tell documents apart. With a realistic collection (J&M uses all 37 Shakespeare plays) the idf values are no longer zero.

### 21.2 Pointwise mutual information (slide 36)

**Intuition.** Do two things occur together **more often than chance**? If *sugar* appears near *apricot* far more often than you would expect from how common each word is on its own, that pairing is meaningful.

**Definition.** For events x and y,

```math
\text{PMI}(x, y) = \log_2 \frac{P(x, y)}{P(x)\,P(y)}
```

- P(x, y): probability that x and y occur **together**.
- P(x) P(y): the probability of seeing them together **if they were independent** (unrelated).
- Ratio > 1 → PMI > 0: they co-occur **more** than chance. Ratio = 1 → PMI = 0: independent. Ratio < 1 → PMI < 0: they avoid each other.

For words (Church & Hanks, 1989): PMI(word₁, word₂) = log₂ [P(word₁, word₂) / (P(word₁) P(word₂))].

**Positive PMI (Niwa & Nitta, 1994):** replace every negative PMI value by zero:

```math
\text{PPMI}(w, c) = \max\left(\log_2 \frac{P(w, c)}{P(w)\,P(c)},\ 0\right)
```

**Why drop negatives?** Negative PMI means "occurs less than chance", which needs enormous corpora to estimate reliably (most pairs are rare anyway), and humans are poor at judging "unrelatedness" too. A zero count gives PMI = log 0 = −∞, which PPMI also turns into 0.

### 21.3 Worked example: PPMI on slide 34's matrix

Estimate the probabilities from the counts. The **total** of all cells is 2 + 2 + 4 + 11 = **19**.

- P(w, c) = count(w, c) / 19
- P(w) = row sum / 19: apricot 2/19, pineapple 2/19, digital 4/19, information 11/19
- P(c) = column sum / 19: computer 3/19, data 7/19, pinch 2/19, result 5/19, sugar 2/19 (aardvark 0)

**PMI(information, data):**

1. P(information, data) = 6/19 = 0.3158
2. P(information) × P(data) = (11/19) × (7/19) = 0.5789 × 0.3684 = 0.2133
3. Ratio = 0.3158 / 0.2133 = 1.4805
4. PMI = log₂ 1.4805 = **0.566**

**PMI(digital, computer)** = log₂[(2/19) / ((4/19)(3/19))] = log₂(2 × 19 / 12) = log₂ 3.167 = **1.663**.

**PMI(apricot, pinch)** = log₂[(1/19) / ((2/19)(2/19))] = log₂(19/4) = log₂ 4.75 = **2.248**: a single co-occurrence of two rare words gives a **large** PMI. This bias towards rare events is PMI's main weakness.

**PMI(information, computer)** = log₂[(1/19) / ((11/19)(3/19))] = log₂(19/33) = **−0.797** → PPMI = **0**.

The full PPMI matrix (notebook Part K):

![Raw counts vs PPMI for slide 34's matrix](images/05_ppmi_heatmap.png)

**A warning the toy example reveals.** On raw counts, cosine(digital, information) = 0.673. On PPMI it drops to **0**: digital keeps only *computer* (1.663) and information keeps only *data* (0.566) and *result* (0.467), so the two rows no longer share any non-zero column. With only 19 counts, PPMI is too noisy. On real corpora (millions of counts) PPMI clearly beats raw counts, which is why slide 35 recommends it.

---

## 22. Cosine Similarity 🟢

**Slides 37–38.**

**Intuition.** Two arrows from the origin are "similar" if they point in the same direction, whatever their lengths. A long document and a short document on the same topic have count vectors of very different length but similar direction. The **cosine of the angle** between them measures direction only: 1 when they point the same way (angle 0°), 0 when perpendicular (90°, nothing in common).

**Definition (slide 37).** For vectors A = (A₁, …, Aₙ) and B = (B₁, …, Bₙ), where (on the slide) Aᵢ is the PPMI value of word A in context i:

```math
\cos(\theta) = S_C(A, B) = \frac{A \cdot B}{\lVert A\rVert\,\lVert B\rVert} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2}\ \sqrt{\sum_{i=1}^{n} B_i^2}}
```

- A · B, the **dot product**, multiplies matching entries and adds them up. It is large when both vectors are large in the same positions.
- $`\lVert A\rVert`$, the **length** (norm) of A, is the square root of the sum of squares. Dividing by both lengths removes the effect of vector size.
- Counts and PPMI values are never negative, so here the cosine is always between **0 and 1**.

### 22.1 Worked example: slide 38

Slide 38 uses a small table with context words large, data, computer:

| | large | data | computer |
|---|---|---|---|
| apricot | 1 | 0 | 0 |
| digital | 0 | 1 | 2 |
| information | 1 | 6 | 1 |

**cosine(apricot, information):**

1. Dot product: 1·1 + 0·6 + 0·1 = 1
2. ‖apricot‖ = √(1 + 0 + 0) = 1; ‖information‖ = √(1 + 36 + 1) = √38 = 6.164
3. cos = 1 / (1 × 6.164) = 1/√38 = **0.162** (slide: .16)

**cosine(digital, information):**

1. Dot product: 0·1 + 1·6 + 2·1 = 0 + 6 + 2 = 8
2. ‖digital‖ = √(0 + 1 + 4) = √5 = 2.236; ‖information‖ = √38 = 6.164
3. cos = 8 / (6.164 × 2.236) = 8 / 13.784 = **0.580** (slide: .58)

**cosine(apricot, digital):** dot product 1·0 + 0·1 + 0·2 = **0**, so the cosine is **0**.

**Answer to the slide's question "Which pair is more similar?"**: digital and information (0.580), far ahead of apricot/information (0.162), with apricot/digital not similar at all. All three values match the notebook (Part K).

### 22.2 Worked example: two Shakespeare plays

cos(Julius Caesar, Henry V) with JC = (8, 12, 1, 0), HV = (15, 36, 5, 0):

1. Dot product = 8·15 + 12·36 + 1·5 + 0·0 = 120 + 432 + 5 + 0 = **557**
2. ‖JC‖ = √(64 + 144 + 1 + 0) = √209 = 14.457
3. ‖HV‖ = √(225 + 1296 + 25 + 0) = √1546 = 39.319
4. cos = 557 / (14.457 × 39.319) = 557 / 568.4 = **0.980**

*Sanity check:* both are war plays, so a value near 1 is what we expect.

---

## 23. Beyond the Slides: Word Sense Disambiguation 🔴

Slide 4 shows why systems must pick the right sense, and slide 26 lists WSD as a use of similarity, but the deck never shows a WSD method. Note 01 §10.3 covered the **Lesk algorithm** (pick the sense whose gloss shares the most words with the sentence) by hand. Here are two methods run on *bass* (notebook Part L).

### 23.1 Lesk on *bass*: a weak baseline

NLTK's `lesk` (simplified Lesk over WordNet glosses):

| Sentence | Lesk's choice | Correct? |
|---|---|---|
| I can hear bass sounds | bass.n.01 "the lowest part of the musical range" | ✓ |
| They like grilled bass | bass.n.01 "the lowest part of the musical range" | ✗ (should be a fish/food sense) |
| The bass line of the song is too weak | bass.n.01 | ✓ (or bass.n.02) |
| He caught a huge bass in the lake | bass.n.02 "the lowest part in polyphonic music" | ✗ (should be a fish) |

Glosses are short, so a sentence rarely shares words with the right gloss; Lesk then falls back on whichever sense comes first.

### 23.2 Similarity-based WSD

**Idea.** Pick the sense of the target word that is **most similar to the other words** in the context. This is the extrinsic use of §12–16.

```
for each sense s of the target word:
    score(s) = sum over context words w of  max over senses c of w:  sim_WUP(s, c)
choose the sense with the highest score
```

Results with Wu-Palmer (notebook Part L):

| Context words | Top sense (score) | Runner-up |
|---|---|---|
| lake, fish | sea_bass.n.01 and freshwater_bass.n.01, tied (1.089) | bass.n.08 fish (1.005) |
| song, guitar | bass.n.07 "member with the lowest range of a family of musical instruments" (0.975) | bass.n.02 (0.778) |
| singer, choir | bass.n.03 "an adult male singer with the lowest voice" (1.357) | bass.n.07 (1.009) |
| dinner, lemon | sea_bass.n.01 / freshwater_bass.n.01, tied (0.963) | bass.n.07 (0.902) |

All four pick a sensible sense where Lesk failed. The ties show WordNet's fine granularity again: two fish-as-food senses sit at the same place in the hierarchy.

**Modern WSD** compares **contextual embeddings** (vectors produced by models like BERT for each word *in its sentence*) of the target word with embeddings of each sense's examples. That builds directly on the distributional ideas of §18–22.

---

## 24. Thesaurus vs Distributional Methods in One Table 🟢

| | Thesaurus-based (§12–16) | Distributional (§18–22) |
|---|---|---|
| Core idea | close in a hand-built IS-A hierarchy | similar contexts in text |
| Resource | WordNet (expensive to build, by experts) | raw text (cheap, any language with a corpus) |
| Compares | **senses** (synsets) | **words** (all senses mixed into one vector) |
| Coverage / recall | limited to listed words; misses slang and new terms | very high |
| Precision | high (human-curated) | lower; finds related and even opposite words |
| Parts of speech | mainly nouns (verbs have shallow hierarchies; adjectives have none) | any word |
| Measures | path, WUP, LCH, Resnik, Lin, JCN | cosine on counts, tf-idf or PPMI vectors (later: embeddings) |
| Typical output range | path, WUP, Lin: 0–1; Resnik: bits; LCH: up to about 3.6 | cosine 0–1 (non-negative vectors) |

---

## 25. 📝 Slide Corrections

Checked against the slide images. Slide numbers are PDF page numbers. None of these changes the main ideas, but each is worth knowing for an exam answer.

1. **Slide 18: "ranges from 0 to 1 (identity)".** It is printed as its own bullet directly after the pathlen definition and before sim_path is introduced, so it reads as a statement about pathlen. But pathlen takes the values 1, 2, 3, … (1 for identity). It is **sim_path** = 1/pathlen that lies in (0, 1], with 1 for identity and never exactly 0 while a path exists.
2. **Slide 18: wordsim formula.** The subscript under "max" is broken across two lines ("senses(w₂" with the closing ")" on the next line). It should read: max over c₁ ∈ senses(w₁), c₂ ∈ senses(w₂) of sim(c₁, c₂).
3. **Slides 20 vs 21: P(root).** Slide 20 says all words are members of the root *entity*, so P(root) = 1. Slide 21's figure (from Lin, 1998) shows **entity 0.395**. The figure was made with an older WordNet in which *entity* was only one of several separate top nodes for nouns, so it did not cover every noun. In WordNet 3.0 all nouns sit under entity.n.01 (e.g. nickel.n.02's path starts entity.n.01 → abstraction.n.06, notebook Part F), and P(entity) = 1 as slide 20 says.
4. **Slide 22: "words(c) be the set of all words that are children of node c".** It should be all **descendants** (children, grandchildren, …). The slide's own example puts *hill* and *coast* in words(geological formation), but they are grandchildren of it (hill under natural elevation, coast under shore, slide 21).
5. **Slide 25: Lin's formula is incomplete.** "Difference: IC(description(A,B)-IC(common(A,B))" is missing a closing parenthesis (should be IC(description(A, B)) − IC(common(A, B))), and the slide never states the final measure. It is sim_Lin(A, B) = IC(common(A, B)) / IC(description(A, B)), which in WordNet becomes 2·IC(LCS) / (IC(c₁) + IC(c₂)) (§16).
6. **Slides 37–38: PPMI vs raw counts.** Slide 37 defines Aᵢ and Bᵢ as **PPMI** values, but slide 38's worked example plugs in **raw counts**. The table on slide 38 (columns large, data, computer) is also a different toy table from slide 34's (no *large* column there; information has computer = 1, data = 6 on both, but digital has computer = 2, data = 1 on both). The arithmetic on slide 38 is correct for its own table (0.16, 0.58, 0).
7. **Slides 7 and 8: "H₂0".** Written with the digit zero; the formula for water is **H₂O** (letter O).
8. **Slide 3: numbering.** The list jumps from the unnumbered homonym definition to "2. Homographs" and "3. Homophones"; item 1 is the general definition of homonyms. Also, the slide presents homographs and homophones as kinds of homonym without saying that a pair can be one without the other (*bass*/*bass* is a homograph but not a homophone; §3).
9. **Slide 26: "Malapropism (spelling error) detection".** A malapropism is a specific kind of spelling error: a **real-word** error, where the wrong word is itself a valid word (*flamingo* for *flamenco*). Ordinary non-word typos (*teh*) need no semantics. Slide 39 drops the word "malapropism".

---

## 26. Real-World Case Studies 🟢

### 26.1 Synonym tests: PMI beats LSA on TOEFL

The TOEFL item on slide 26 is from a real benchmark of 80 synonym questions. Turney (2001) answered them with **PMI-IR**: the PMI of slide 36, estimated by counting hits from a Web search engine. PMI-IR scored **74%** on the 80 TOEFL questions (and 74% on 50 ESL questions), against **64%** for Latent Semantic Analysis (LSA), an earlier distributional method based on a compressed term-document matrix (Turney, arXiv cs/0212033, abstract). The lesson of §18 at Web scale: with enough text, simple co-occurrence statistics answer vocabulary questions as well as many learners.

### 26.2 Information content vs edge counting, measured

Resnik (1995) introduced the measure of §15 and tested it intrinsically (§17): its correlation with human similarity judgments was **r = 0.79**, against **r = 0.66** for the traditional edge-counting (path) approach, with **r = 0.90** as the upper bound set by humans doing the same task (Resnik, arXiv cmp-lg/9511007, abstract). This is the evidence behind the move from §12 to §14–16: corpus probabilities fix the "all edges are equal" problem.

### 26.3 Word2Vec is secretly PPMI

Mikolov et al. (2013) trained word vectors (Word2Vec) from a **1.6 billion** word dataset in **less than a day**, and evaluated them on word similarity (arXiv 1301.3781, abstract). Levy & Goldberg (2014) then showed that Word2Vec's skip-gram with negative sampling is **implicitly factorizing a word-context matrix whose cells are the PMI of word and context, shifted by a global constant**, and that a sparse **Shifted Positive PMI** matrix itself does well on word similarity (NeurIPS 2014, abstract). So the term-context matrix and PPMI of §20–21 are the direct ancestors of the embeddings covered later in this course.

### 26.4 IndoWordNet: WordNets for Indian languages

WordNet's design has been copied for many languages. **IndoWordNet**, from the Center for Indian Language Technology (CFILT) at IIT Bombay, links WordNets for Indian languages; its search page lists 18 Indian languages including **Kannada**, Hindi, Marathi, Tamil, Telugu, Malayalam, Bengali, Sanskrit and Urdu, plus English. It started from the Hindi WordNet (Narayan, Chakrabarti, Pande & Bhattacharyya, 2002). Any Kannada NLP project needing synonyms, hypernyms or sense lists (for example for WSD before Kannada-English translation) can start from it.

### 26.5 Word senses inside machine translation and text-to-speech

Slide 4's MT and TTS examples are real engineering problems. Carpuat & Wu (2007), "Improving Statistical Machine Translation Using Word Sense Disambiguation" (EMNLP-CoNLL 2007), integrated word sense disambiguation into a statistical machine translation system and, as the title says, improved its translations. In TTS, every system's text-normalisation front end has to choose pronunciations for heteronyms such as *bass*, *lead*, *read* and *live*, which is sense disambiguation driven by context.

---

## 27. ⚠️ Common Confusions

| Confusion | Reality |
|---|---|
| "Homonymy and polysemy are the same: one word, many meanings." | Homonymy: **unrelated** meanings (river bank / money bank). Polysemy: **related** meanings (bank institution / bank building). |
| "All homographs are homophones." | *bass* (fish) and *bass* (music) are spelled the same but pronounced differently. |
| "Synonyms are interchangeable everywhere." | Almost never: register, politeness and genre differ (*water*/*H₂O*), and synonymy holds between **senses** (*big sister* ≠ *large sister*). |
| "Antonyms are very different words." | They differ in **one** feature and are otherwise very similar, which is why distributional methods often rate them as similar. |
| "Hypernym = more specific." | **Hyper = super = more general.** *vehicle* is the hypernym of *car*; *car* is the hyponym. |
| "San Francisco is a hyponym of city." | It is an **instance** of city. Hyponymy relates classes; instances are individuals. |
| "WordNet's hierarchy is a tree." | A synset can have several parents (bass.n.03 has two paths to entity), so it is a DAG. |
| "pathlen ranges from 0 to 1." | pathlen = 1, 2, 3, …; **sim_path** = 1/pathlen ranges in (0, 1]. |
| "pathlen counts edges." | pathlen = edges **+ 1**. nickel→coin is 1 edge, pathlen 2, sim 0.5. |
| "Resnik similarity is between 0 and 1." | It is an information value (bits or nats) with no upper bound. Lin and WUP are in [0, 1]. |
| "Higher IC = more general concept." | The opposite: general concepts are probable, so low IC. *entity* has IC near 0. |
| "LCS means longest common subsequence here." | In this lecture LCS is the **lowest common subsumer** (the most specific shared ancestor). Same letters as Note 03's longest-common-subsequence, different idea. |
| "tf-idf = 0 means the word is absent." | It can also mean the word is in **every** document (idf = log 1 = 0), like *battle* in §21.1. |
| "PMI can be used as is." | Negative and −∞ values are unreliable; PPMI clips them to 0. PMI also overrates rare pairs. |
| "Cosine is just the dot product." | The dot product grows with vector length; cosine divides by both lengths so only direction matters. |
| "Distributional similarity compares senses." | A plain count vector mixes **all** senses of a word into one row (*bank* river and money together). |

---

## 28. 📝 Exam / Interview Questions

<details>
<summary><b>Q1.</b> Define lemma, wordform and sense, using <i>bank</i>.</summary>

A **wordform** is the word as it appears in text (*banks*, *banking*). The **lemma** is the dictionary form shared by those wordforms (*bank*). A **sense** is a discrete representation of one aspect of the lemma's meaning, e.g. sense 1 "financial institution", sense 2 "sloping land beside a river". WordNet lists 18 senses for *bank* (10 noun, 8 verb).

</details>

<details>
<summary><b>Q2.</b> Distinguish homonymy, polysemy and metonymy with one example each.</summary>

**Homonymy:** same form, unrelated meanings: *bat* (animal) vs *bat* (cricket). **Polysemy:** one word, related meanings: *bank* (institution) vs *bank* (the building of the institution). **Metonymy / systematic polysemy:** a related-meaning pattern that applies to a whole class of words: building ↔ organization (*school*, *university*, *hospital*), author ↔ works (*Jane Austen*), tree ↔ fruit (*plum*, *mango*).

</details>

<details>
<summary><b>Q3.</b> Why are there "few or no perfect synonyms"?</summary>

Perfect synonyms would be substitutable in **all** contexts with the same propositional meaning **and** the same acceptability. Even when the facts stated are identical, words differ in politeness, slang, register and genre (*water* vs *H₂O*). Also, synonymy holds between senses: *big* and *large* share the size sense but only *big* has the "older" sense (*big sister*).

</details>

<details>
<summary><b>Q4.</b> Give the formulas for pathlen, sim_path and wordsim, and compute sim_path(nickel, currency) on the slide tree.</summary>

pathlen(c₁, c₂) = 1 + number of edges on the shortest hypernym-graph path. sim_path = 1/pathlen. wordsim(w₁, w₂) = max over c₁ ∈ senses(w₁), c₂ ∈ senses(w₂) of sim(c₁, c₂). nickel → coin → coinage → currency is 3 edges, pathlen 4, sim_path = **0.25**.

</details>

<details>
<summary><b>Q5.</b> What is information content and why does Resnik use the LCS?</summary>

IC(c) = −log P(c), where P(c) is the probability that a random corpus word is an instance of c (counted by adding each word's count to all its ancestors). Rare, specific concepts have high IC. Resnik measures similarity as the information two concepts **share**; everything they share is captured by their most specific common ancestor, the LCS, so sim_Resnik = IC(LCS).

</details>

<details>
<summary><b>Q6.</b> How does Lin's measure improve on Resnik's?</summary>

Resnik looks only at the shared part, so every pair under the same LCS gets the same score. Lin also accounts for the **differences**: sim_Lin = 2·IC(LCS) / (IC(c₁) + IC(c₂)), the fraction of the total information that is shared. On slide 21's tree, Resnik gives hill/coast and hill/shore the same 9.150 bits, while Lin gives 0.587 and 0.626.

</details>

<details>
<summary><b>Q7.</b> State the distributional hypothesis and the two quotations from the slides.</summary>

Words that occur in similar contexts tend to have similar meanings. Harris (1954): "*oculist* and *eye-doctor* … occur in almost the same environments … If A and B have almost identical environments we say that they are synonyms." Firth (1957): "You shall know a word by the company it keeps!"

</details>

<details>
<summary><b>Q8.</b> Compare a term-document matrix and a term-context matrix.</summary>

Term-document: rows = words, columns = documents, cells = count of the word in the document; document columns compare documents, word rows compare words, and the "context" is the whole document. Term-context: rows = target words, columns = context words, cells = how often the context word appears within a small window (e.g. 10 words) or paragraph around the target. The smaller context captures meaning better. tf-idf is the usual weighting for the first, PPMI for the second.

</details>

<details>
<summary><b>Q9.</b> Why PPMI rather than PMI?</summary>

PMI is negative when two words co-occur less than chance, and −∞ when they never co-occur. Negative values are unreliable without huge corpora, and −∞ breaks arithmetic. PPMI = max(PMI, 0) keeps only the informative "more than chance" associations.

</details>

<details>
<summary><b>Q10.</b> Intrinsic vs extrinsic evaluation of word similarity: definitions and examples.</summary>

**Intrinsic:** correlate the measure's scores with human similarity ratings (usually Spearman's ρ over a list of word pairs). **Extrinsic:** use the measure inside a task and measure the task: malapropism (real-word spelling error) detection, WSD, essay grading, TOEFL synonym questions.

</details>

---

## 29. 📝 Practice Problems

26 problems: 🟢 basic · 🟡 exam-standard · 🔴 beyond the slides. Every number was checked in the notebook (Parts F–M). "Slide tree" means the hierarchy of slides 17–19; "slide 21 tree" the probability tree of slide 21.

<details>
<summary><b>P1 🟢 (MCQ).</b> "He sat on the <b>bank</b>" vs "He robbed the <b>bank</b>" is an example of (a) polysemy (b) homonymy (c) metonymy (d) synonymy.</summary>

**(b) homonymy.** River bank and money bank are unrelated meanings that share a form (they are homographs and homophones).

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> Which pair are homophones but not homographs? (a) bat/bat (b) bass/bass (c) piece/peace (d) car/automobile</summary>

**(c) piece/peace**: same sound, different spelling. (a) is both, (b) is a homograph only (different pronunciations), (d) is synonymy.

</details>

<details>
<summary><b>P3 🟢.</b> Classify the use of <i>university</i> in (i) "The university is next to the lake" and (ii) "The university raised its fees". What is the relationship called?</summary>

(i) the **building** (or campus), (ii) the **organization**. The building ↔ organization alternation applies to a whole class of words (school, hospital, university), so it is **metonymy / systematic polysemy** (slide 6). WordNet lists both: university.n.02 "establishment where a seat of higher learning is housed…" and university.n.03 "a large and diverse institution of higher learning…".

</details>

<details>
<summary><b>P4 🟢.</b> Why does a text-to-speech system care about the sense of <i>bass</i>, while a speech recognizer mostly does not?</summary>

The two senses are pronounced differently (fish ≈ "mass", music ≈ "base"). A TTS system starts from the spelling and must choose the pronunciation, so it needs the sense. A recognizer hears the sound; each pronunciation maps to the same spelling *bass*, so it can output the word correctly without deciding the sense (a later component may still need it).

</details>

<details>
<summary><b>P5 🟢.</b> Fill in: <i>rose</i> is a ___ of <i>flower</i>; <i>furniture</i> is a ___ of <i>chair</i>; <i>Bengaluru</i> is an ___ of <i>city</i>.</summary>

rose is a **hyponym** of flower; furniture is a **hypernym** (superordinate) of chair; Bengaluru is an **instance** of city (an individual, a proper noun, not a subclass).

</details>

<details>
<summary><b>P6 🟡.</b> Explain why "?Miss Nelson became a kind of large sister to Benjamin" sounds odd while the same sentence with <i>big</i> is fine. What does this show about synonymy?</summary>

*big* has a sense "older, grown up" (big sister = older sister); *large* has only the size senses. In WordNet, the synset adult.s.01 contains *big, grown, grownup, full-grown…* but not *large*. So *big* and *large* are synonyms only in the size sense. Synonymy is a relation between **senses**, not between whole words.

</details>

<details>
<summary><b>P7 🟢.</b> Classify each antonym pair as binary, scale (gradable) or reversive: hot/cold, alive/dead, rise/fall, long/short, up/down.</summary>

hot/cold: **scale** (warm and cool lie between). alive/dead: **binary** (not alive = dead). rise/fall: **reversive** (opposite directions of change). long/short: **scale**. up/down: **reversive** (opposite directions of motion).

</details>

<details>
<summary><b>P8 🟢 (numerical).</b> On the slide tree compute pathlen and sim_path for (a) dime, money and (b) coin, budget.</summary>

(a) dime → coin → coinage → currency → medium of exchange → money: 5 edges, pathlen **6**, sim = 1/6 = **0.167**.

(b) coin → coinage → currency → medium of exchange → money → fund → budget: 6 edges, pathlen **7**, sim = 1/7 = **0.143**.

</details>

<details>
<summary><b>P9 🟡.</b> Word w₁ has senses a₁, a₂; w₂ has senses b₁, b₂. sim(a₁,b₁) = 0.10, sim(a₁,b₂) = 0.25, sim(a₂,b₁) = 0.50, sim(a₂,b₂) = 0.20. What is wordsim(w₁, w₂)? Which senses does it assume?</summary>

wordsim = max of the four = **0.50**, assuming senses a₂ and b₁. (The max rule assumes people compare the most compatible senses.)

</details>

<details>
<summary><b>P10 🟡.</b> In real WordNet, wordsim_path(nickel, money) = 0.2, but sim_path(nickel.n.02, money.n.01) = 0.167. Explain.</summary>

*money* has 3 noun senses. money.n.01 sits under medium_of_exchange, 5 edges from nickel.n.02 (pathlen 6, 0.167). money.n.03, "the official currency issued by a government", sits directly under currency.n.01: nickel → coin → coinage → currency → money.n.03 is 4 edges, pathlen 5, sim **0.2**. wordsim takes the max over sense pairs, so it picks money.n.03.

</details>

<details>
<summary><b>P11 🔴.</b> Compute Wu-Palmer for nickel, money (a) on the slide tree with standard at depth 1, (b) in WordNet where standard is at depth 5. Why do they differ?</summary>

(a) depth(nickel) = 6, depth(money) = 3, LCS = medium of exchange, depth 2. WUP = 2·2/(6 + 3) = 4/9 = **0.444**.

(b) Every depth grows by 4: depth(nickel) = 10, depth(money) = 7, depth(LCS) = 6. WUP = 12/17 = **0.706** (NLTK agrees).

They differ because WUP uses absolute depth: the same local structure placed deeper in a hierarchy looks more similar. Path similarity (0.167 in both) does not change.

</details>

<details>
<summary><b>P12 🔴.</b> With D = 19, compute the Leacock-Chodorow similarity for pathlen 2 and pathlen 6.</summary>

LCH = −ln(pathlen / (2D)) = −ln(pathlen/38). pathlen 2: −ln(2/38) = ln 19 = **2.944**. pathlen 6: −ln(6/38) = ln 6.333 = **1.846**. (These are nickel/coin and nickel/money.n.01 in NLTK.)

</details>

<details>
<summary><b>P13 🟡 (numerical).</b> A toy corpus has N = 1000 nouns: hill 6, ridge 2, grotto 1, coast 5, cave 4, shore 2. Compute P and IC (bits) for <i>natural elevation</i> = {hill, ridge} and <i>geological formation</i> = all six.</summary>

P(natural elevation) = 8/1000 = **0.008**, IC = −log₂ 0.008 = **6.966 bits**.

P(geological formation) = 20/1000 = **0.02**, IC = −log₂ 0.02 = **5.644 bits**.

The parent has the higher probability and the lower IC, as it must.

</details>

<details>
<summary><b>P14 🟢.</b> Convert P(geological-formation) = 0.00176 to information content in bits.</summary>

IC = −log₂ 0.00176 = −ln 0.00176 / ln 2 = 6.342 / 0.6931 = **9.150 bits**.

</details>

<details>
<summary><b>P15 🟡.</b> Using the slide 21 tree, compute Resnik similarity (bits) for (a) hill, shore and (b) hill, natural-elevation. Which is more similar?</summary>

(a) LCS = geological-formation: Resnik = −log₂ 0.00176 = **9.150 bits**.

(b) LCS = natural-elevation itself: Resnik = −log₂ 0.000113 = **13.111 bits**.

(b) is more similar: they share a more specific (rarer) ancestor.

</details>

<details>
<summary><b>P16 🟡.</b> Using the slide 21 tree, compute Lin similarity for hill, shore and hill, natural-elevation.</summary>

IC values (bits): hill 15.691, shore 13.546, natural-elevation 13.111, geological-formation 9.150.

hill, shore: 2 × 9.150 / (15.691 + 13.546) = 18.300 / 29.237 = **0.626**.

hill, natural-elevation: 2 × 13.111 / (15.691 + 13.111) = 26.222 / 28.802 = **0.910**.

</details>

<details>
<summary><b>P17 🔴.</b> Compute the Jiang-Conrath distance and similarity for hill, coast on the slide 21 tree.</summary>

dist = IC(hill) + IC(coast) − 2·IC(LCS) = 15.6913 + 15.4986 − 2 × 9.1502 = 31.1899 − 18.3004 = **12.889 bits** (with three-decimal IC values the subtraction gives 12.890; the difference is only rounding). sim_JCN = 1/12.889 = **0.0776**.

</details>

<details>
<summary><b>P18 🟢 (numerical).</b> From the Shakespeare matrix, compute cosine(fool, clown). fool = (37, 58, 1, 5), clown = (6, 117, 0, 0).</summary>

Dot = 37·6 + 58·117 + 1·0 + 5·0 = 222 + 6786 = **7008**. ‖fool‖ = √(1369 + 3364 + 1 + 25) = √4759 = 68.99. ‖clown‖ = √(36 + 13689) = √13725 = 117.15. cos = 7008 / (68.99 × 117.15) = 7008 / 8082 = **0.867**.

</details>

<details>
<summary><b>P19 🟡.</b> Which pair of plays is most similar by cosine, and what is the value? Which pair is least similar?</summary>

Most similar: **Julius Caesar / Henry V, 0.980** (dot 557, lengths √209 and √1546). Least similar: **Twelfth Night / Julius Caesar, 0.048** (Twelfth Night is dominated by *clown* = 117, which Julius Caesar never uses). Full table in notebook Part J.

</details>

<details>
<summary><b>P20 🟡 (numerical).</b> Compute tf-idf (J&M definition, log₁₀) for <i>clown</i> in Twelfth Night and in As You Like It, with N = 4 plays. Why is tf-idf of <i>fool</i> zero everywhere?</summary>

clown appears in 2 plays: idf = log₁₀(4/2) = 0.301. Twelfth Night: tf = 1 + log₁₀ 117 = 3.068, tf-idf = 3.068 × 0.301 = **0.924**. As You Like It: tf = 1 + log₁₀ 6 = 1.778, tf-idf = **0.535**.

*fool* occurs in all 4 plays: idf = log₁₀(4/4) = 0, so every tf-idf is 0. A word in every document cannot distinguish documents.

</details>

<details>
<summary><b>P21 🟡 (numerical).</b> From slide 34's matrix (total 19), compute PMI(digital, computer), PMI(information, result) and PMI(information, computer), and the PPMI of each.</summary>

Row sums: digital 4, information 11. Column sums: computer 3, result 5.

PMI(digital, computer) = log₂[(2/19) / ((4/19)(3/19))] = log₂(38/12) = log₂ 3.167 = **1.663** → PPMI 1.663.

PMI(information, result) = log₂[(4/19) / ((11/19)(5/19))] = log₂(76/55) = log₂ 1.382 = **0.467** → PPMI 0.467.

PMI(information, computer) = log₂[(1/19) / ((11/19)(3/19))] = log₂(19/33) = **−0.797** → PPMI **0**.

</details>

<details>
<summary><b>P22 🟡.</b> Recompute the three cosines of slide 38 and say which pair is most similar.</summary>

apricot (1,0,0), digital (0,1,2), information (1,6,1).

apricot·information = 1, lengths 1 and √38: cos = 1/√38 = **0.162**.

digital·information = 6 + 2 = 8, lengths √5 and √38: cos = 8/√190 = 8/13.784 = **0.580**.

apricot·digital = 0: cos = **0**.

Most similar: **digital, information**.

</details>

<details>
<summary><b>P23 🟡.</b> Human ratings rank five pairs 1–5; a measure ranks them 1, 3, 2, 4, 5. Compute Spearman's ρ.</summary>

d = 0, −1, +1, 0, 0, so Σd² = 2. ρ = 1 − 6·2 / (5·(25 − 1)) = 1 − 12/120 = **0.9**.

</details>

<details>
<summary><b>P24 🟢.</b> Classify as intrinsic or extrinsic: (a) Spearman correlation with SimLex-999 ratings; (b) accuracy on TOEFL synonym questions; (c) improvement in WSD accuracy when a similarity measure is used; (d) correlation with 30 pairs rated by students.</summary>

(a) **intrinsic**; (b) **extrinsic** (task-based, as on slide 26); (c) **extrinsic**; (d) **intrinsic**.

</details>

<details>
<summary><b>P25 🔴.</b> On slide 34's matrix, cosine(digital, information) is 0.673 with raw counts but 0 with PPMI. Explain, and say whether this means PPMI is a bad idea.</summary>

PPMI keeps only above-chance cells. digital's only positive PMI is with *computer* (1.663); information's are with *data* (0.566) and *result* (0.467). Their shared contexts (computer for information: −0.797; data and result for digital: −0.559 and −0.074) are all below chance and clipped to 0, so the vectors share no non-zero column and the cosine is 0. This is an artefact of only 19 counts: probabilities are too noisy. On real corpora with millions of co-occurrences PPMI vectors work much better than raw counts, so PPMI is not a bad idea; it needs enough data (and is often combined with smoothing).

</details>

<details>
<summary><b>P26 🔴 (long answer).</b> A Kannada news search engine must match queries with articles that use different words for the same idea. Compare using IndoWordNet path/Lin similarity with using a PPMI term-context matrix built from Kannada news. Give two advantages of each and recommend a design.</summary>

**Thesaurus (IndoWordNet):** (1) high precision: links are made by linguists, so *synonyms* are real synonyms; (2) works per **sense**, so it can separate homonyms. Drawbacks: limited coverage (new words, names, slang, transliterated English are missing), Lin needs a sense-tagged or at least lemmatized corpus for IC, and Kannada's rich morphology means words must be lemmatized before lookup (Note 02).

**Distributional (PPMI from news):** (1) huge coverage, learns new terms automatically from the same domain as the queries; (2) no expert labour, just text. Drawbacks: mixes senses in one vector, finds related or opposite words (lower precision), needs a large corpus and good tokenization.

**Recommendation:** use distributional vectors (today, embeddings derived from the same PPMI idea, §26.3) for broad recall when expanding queries, and use IndoWordNet to filter or re-rank expansions (keep true synonyms and hyponyms, drop antonyms). Evaluate intrinsically on a small set of human-rated Kannada word pairs and extrinsically by retrieval accuracy.

</details>

---

## 30. 🧾 Cheat Sheet

| Term | One-line meaning |
|---|---|
| Lemma / sense | dictionary form / one discrete meaning of it |
| Homonymy | same form, **unrelated** meanings (bank/bank) |
| Homograph / homophone | same spelling / same sound |
| Polysemy | one word, **related** meanings |
| Metonymy (systematic polysemy) | regular pattern: building↔organization, author↔works, tree↔fruit |
| Synonymy | same propositional meaning; perfect synonyms rare; a relation between senses |
| Antonymy | opposite in one feature: binary, scale, reversive |
| Hyponym / hypernym | more specific / more general (IS-A) |
| Instance | an individual (San Francisco) of a class (city) |
| Synset | WordNet's set of synonymous lemmas = one sense |
| LCS | lowest common subsumer: most specific shared ancestor |

| Measure | Formula | Range |
|---|---|---|
| pathlen | 1 + edges on shortest path | 1, 2, 3, … |
| sim_path | 1 / pathlen | (0, 1] |
| wordsim | max over sense pairs of sim | as sim |
| 🔴 Wu-Palmer | 2·depth(LCS) / (depth(c₁) + depth(c₂)), root depth 1 | (0, 1] |
| 🔴 Leacock-Chodorow | −log(pathlen / 2D) | up to log 2D |
| P(c) | Σ_{w ∈ words(c)} count(w) / N | P(root) = 1 |
| IC | −log P(c) | ≥ 0 |
| Resnik | IC(LCS) | bits / nats |
| Lin | 2·IC(LCS) / (IC(c₁) + IC(c₂)) | [0, 1] |
| 🔴 JCN distance | IC(c₁) + IC(c₂) − 2·IC(LCS) | ≥ 0 |
| tf-idf | (1 + log₁₀ count) × log₁₀(N / df) | ≥ 0 |
| PMI | log₂ P(x,y) / (P(x) P(y)) | −∞ … +∞ |
| PPMI | max(PMI, 0) | ≥ 0 |
| cosine | A·B / (‖A‖ ‖B‖) | [0, 1] for counts |

**Slide numbers to remember:** nickel-coin 0.5, fund-budget 0.5, nickel-currency 0.25, nickel-money 0.17, coinage-Richter 0.17; Lin(hill, coast) = 0.59; cos(apricot, information) = 0.16, cos(digital, information) = 0.58, cos(apricot, digital) = 0.

```python
from nltk.corpus import wordnet as wn, brown
ic = wn.ic(brown)                                  # IC counted on Brown (add-1, natural log)
n, c = wn.synset('nickel.n.02'), wn.synset('coin.n.01')
n.path_similarity(c), n.wup_similarity(c), n.lch_similarity(c)   # 0.5, 0.947, 2.944
n.res_similarity(c, ic), n.lin_similarity(c, ic)                  # 7.361, 0.777
n.lowest_common_hypernyms(c)                       # [Synset('coin.n.01')]
wn.synset('bass.n.03').hypernym_paths()            # 2 paths to entity.n.01
```

---

## 31. 📚 Go Deeper: Curated Links

The lecture slides contain no hyperlinks. All links below were checked and open.

| What | Why | Link |
|---|---|---|
| Textbook: senses | homonymy, polysemy, sense relations, WordNet, WSD | [Jurafsky & Martin SLP3, Appendix I *Word Senses and WordNet*](https://web.stanford.edu/~jurafsky/slp3/I.pdf) |
| Textbook: vectors | term-document and term-context matrices, tf-idf, PPMI, cosine, then embeddings | [J&M SLP3, Ch. 5 *Embeddings*](https://web.stanford.edu/~jurafsky/slp3/5.pdf) · [its slides](https://web.stanford.edu/~jurafsky/slp3/slides/vector25aug.pdf) |
| WordNet in Python | every function used in this note | [NLTK WordNet HOWTO](https://www.nltk.org/howto/wordnet.html) · [nltk.wsd (Lesk)](https://www.nltk.org/api/nltk.wsd.html) |
| WordNet overview | history, structure, other-language wordnets | [Wikipedia: WordNet](https://en.wikipedia.org/wiki/WordNet) |
| Resnik (1995) | the information-content measure of §15 and its evaluation | [arXiv cmp-lg/9511007](https://arxiv.org/abs/cmp-lg/9511007) |
| Church & Hanks | PMI for words (slide 36) | [ACL 1989, P89-1010](https://aclanthology.org/P89-1010/) · [Computational Linguistics 1990, J90-1003](https://aclanthology.org/J90-1003/) |
| Turney (2001) | PMI-IR on TOEFL synonym questions (§26.1) | [arXiv cs/0212033](https://arxiv.org/abs/cs/0212033) |
| Word2Vec | the step from count vectors to learned embeddings | [Mikolov et al. 2013, arXiv 1301.3781](https://arxiv.org/abs/1301.3781) |
| Word2Vec = PMI | why §21's PPMI matrix is still relevant | [Levy & Goldberg, NeurIPS 2014](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization) · [Levy, Goldberg & Dagan, TACL 2015](https://aclanthology.org/Q15-1016/) |
| Similarity vs relatedness | a benchmark built to separate them | [SimLex-999](https://fh295.github.io/simlex.html) |
| WSD in translation | §26.5 | [Carpuat & Wu, EMNLP-CoNLL 2007](https://aclanthology.org/D07-1007/) |
| Indian-language wordnets | Kannada, Hindi and 16 more | [IndoWordNet (CFILT, IIT Bombay)](https://www.cfilt.iitb.ac.in/indowordnet/) |
| Lin (1998) | "An Information-Theoretic Definition of Similarity", ICML 1998: source of slide 21's tree and §16's formula | (paper title for library search) |

---

⬅️ [04 · Syntactic Processing: Parsing](04-Syntactic-Processing-Parsing.md) · [SNLP Index](README.md) · ➡️ [06 · Speech Processing: Motivation, Applications and Speech Production](06-Speech-Processing-Motivation-and-Production.md)
