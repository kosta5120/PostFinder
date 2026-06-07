# Corpus Manifest

**Corpus name:** Social Media Posts — Facebook, Twitter, Instagram

**Domain:** Social media content (fashion events, political news, lifestyle, e-commerce, pop culture)

**Source of documents:** MongoDB export from a social media monitoring platform (`admin.*Posts` collections)

**Number of documents:** 17,741 posts total
- Facebook: 10,496 posts
- Twitter: 3,966 posts
- Instagram: 3,279 posts

**Approximate number of pages / tokens:** ~600,000–900,000 tokens (avg ~40–80 tokens per post)

**File types:** JSON (array of objects)

**License / permission:** Internal dataset — not for redistribution

**Why this corpus is suitable for RAG:**
The dataset contains highly specific, time-stamped, user-attributed social media posts covering concrete facts (engagement counts, exact dates, event names, user identities, locations) that a baseline LLM will not know from training data. It is multilingual (English, Hebrew, Chinese, and others), covers multiple platforms with different metadata schemas, and includes domain-specific content (NYFW fashion coverage, political news, Hello Kitty merchandise) where retrieval from the actual posts is necessary for accurate factual answers.

**What kind of questions should the system answer:**
- Who posted about a specific event or topic?
- How many likes/retweets/comments did a specific post receive?
- When was a specific post published?
- What hashtags or mentions appeared in posts about X?
- Which platform had posts about a given topic?
- Who has more followers / engagement: user A or user B?
- What location was associated with a specific post?
- Were there any posts about X that received zero engagement?
- What did a specific user post on a given date?
- What is the content of posts matching a specific keyword or theme?
