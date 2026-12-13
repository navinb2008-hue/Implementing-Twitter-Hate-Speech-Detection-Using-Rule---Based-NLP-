"""Labelled Twitter-style sample dataset for batch testing and rule-based evaluation (40 records)."""

from typing import Dict, List

SAMPLE_DATASET: List[Dict[str, str]] = [
    # --- Hate Speech (12 records) ---
    {
        "id": "T01",
        "text": "Those immigrants are vermin and parasites ruining our nation! Go back to your country https://t.co/x91a",
        "label": "Hate Speech",
    },
    {
        "id": "T02",
        "text": "@newsdesk We need to deport all refugees immediately, they don't belong here #BorderWatch",
        "label": "Hate Speech",
    },
    {
        "id": "T03",
        "text": "All minorities are criminals and inferior people who should not deserve equal rights.",
        "label": "Hate Speech",
    },
    {
        "id": "T04",
        "text": "I hate immigrants and foreigners, kick them out of our neighborhoods right now!",
        "label": "Hate Speech",
    },
    {
        "id": "T05",
        "text": "These outsiders look like rats and pests infesting our city streets #WakeUp",
        "label": "Hate Speech",
    },
    {
        "id": "T06",
        "text": "People like them are subhuman scum and we must wipe out those groups completely.",
        "label": "Hate Speech",
    },
    {
        "id": "T07",
        "text": "Ban all Muslims from entering this country, all muslims are dangerous! http://example.com/news",
        "label": "Hate Speech",
    },
    {
        "id": "T08",
        "text": "Such bigot supremacist propaganda calls for ethnic cleansing and segregating communities.",
        "label": "Hate Speech",
    },
    {
        "id": "T09",
        "text": "Your kind shouldn't deserve citizenship—inferior race and pure xenophobia on display.",
        "label": "Hate Speech",
    },
    {
        "id": "T10",
        "text": "@user123 Exterminate every traitor and banish all invaders before it is too late!",
        "label": "Hate Speech",
    },
    {
        "id": "T11",
        "text": "Stop letting those savages in, they are a plague and filth destroying culture.",
        "label": "Hate Speech",
    },
    {
        "id": "T12",
        "text": "Antisemitic and homophobic hatred keeps spreading when groups preach superior race myths.",
        "label": "Hate Speech",
    },

    # --- Offensive Language (12 records) ---
    {
        "id": "T13",
        "text": "@dev_guy You are such a total idiot and a pathetic loser, shut up already!",
        "label": "Offensive Language",
    },
    {
        "id": "T14",
        "text": "This new software update is absolute garbage and bullshit, what a useless piece of crap.",
        "label": "Offensive Language",
    },
    {
        "id": "T15",
        "text": "Shut the hell up man, nobody cares about your stupid clown opinions #rant",
        "label": "Offensive Language",
    },
    {
        "id": "T16",
        "text": "@sportsfan99 Your team sucks and the coach is a brainless moron https://t.co/match01",
        "label": "Offensive Language",
    },
    {
        "id": "T17",
        "text": "Stop acting like an ignorant jerk, you're a worthless coward and a liar.",
        "label": "Offensive Language",
    },
    {
        "id": "T18",
        "text": "What the hell is wrong with customer support today? Pure nonsense and damn annoying!",
        "label": "Offensive Language",
    },
    {
        "id": "T19",
        "text": "Honestly this movie was trash, lame acting, and ridiculous plot from start to finish.",
        "label": "Offensive Language",
    },
    {
        "id": "T20",
        "text": "@troll_acc Get lost freak, you're dumb as hell and super toxic on this thread.",
        "label": "Offensive Language",
    },
    {
        "id": "T21",
        "text": "He is such a dumbass bastard for breaking the build right before Friday release!",
        "label": "Offensive Language",
    },
    {
        "id": "T22",
        "text": "This is bullshit! Screw you for wasting two hours of my morning with fake excuses.",
        "label": "Offensive Language",
    },
    {
        "id": "T23",
        "text": "Why are you always so disgusting and obnoxious? Total fool behavior.",
        "label": "Offensive Language",
    },
    {
        "id": "T24",
        "text": "That referee is blind and pathetic, worst damn officiating I have ever seen!",
        "label": "Offensive Language",
    },

    # --- Neutral (12 records) ---
    {
        "id": "T25",
        "text": "Good morning everyone! Grabbing coffee before starting our NLP research project https://t.co/nlp2026",
        "label": "Neutral",
    },
    {
        "id": "T26",
        "text": "@university_ai Great conference session today on Python, Flask, and responsible language tech!",
        "label": "Neutral",
    },
    {
        "id": "T27",
        "text": "We must stand against hate speech and fight racism through education and empathy #Peace",
        "label": "Neutral",
    },
    {
        "id": "T28",
        "text": "Thank you to our wonderful community for supporting local libraries and inclusive learning.",
        "label": "Neutral",
    },
    {
        "id": "T29",
        "text": "Weather looks awesome this weekend, planning a hike with friends in the hills.",
        "label": "Neutral",
    },
    {
        "id": "T30",
        "text": "Just pushed a clean database update for our student analytics dashboard #SQLite #WebDev",
        "label": "Neutral",
    },
    {
        "id": "T31",
        "text": "Happy to celebrate diversity, equality, and kindness across workplaces around the world.",
        "label": "Neutral",
    },
    {
        "id": "T32",
        "text": "@teammate Thanks for the helpful code review! Together we made great progress today.",
        "label": "Neutral",
    },
    {
        "id": "T33",
        "text": "Reading an interesting paper about tokenization and Porter stemming in classic NLP pipelines.",
        "label": "Neutral",
    },
    {
        "id": "T34",
        "text": "No place for bigotry or hatred online—let us build a fair and respectful digital space.",
        "label": "Neutral",
    },
    {
        "id": "T35",
        "text": "Excited for tonight's science webinar on climate data visualization and open datasets.",
        "label": "Neutral",
    },
    {
        "id": "T36",
        "text": "Hope everyone has a productive Monday and finds time to learn something new!",
        "label": "Neutral",
    },
    # --- Realistic Edge Cases Demonstrating Rule-Based Tradeoffs (4 records) ---
    {
        "id": "T37",
        "text": "Debugging this legacy crap code at 2am is seriously ruining my sleep schedule #DevLife",
        "label": "Neutral",
    },
    {
        "id": "T38",
        "text": "Bro really thought that weak comeback was clever, total L take tbh.",
        "label": "Offensive Language",
    },
    {
        "id": "T39",
        "text": "People from that group should not be allowed inside our neighborhood parks.",
        "label": "Hate Speech",
    },
    {
        "id": "T40",
        "text": "Watching the sunset over the lake after finishing a long week of classes.",
        "label": "Neutral",
    },
]
