const fs = require('fs');
const path = 'c:/Users/dhruv/Desktop/LandingPages/landingpage1/src/App.tsx';
let content = fs.readFileSync(path, 'utf8');

// Match the broken fetch and the malformed if statement
const targetPattern = /const response = await fetch\('https:\/\/api\.openai\.com\/v1\/chat\/completions', \{\r?\n\s+if \(!response\.ok\) \{/;

const replacement = `const response = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': \`Bearer \${apiKey}\`,
      },
      body: JSON.stringify({
        model: 'gpt-4o-mini',
        messages,
        temperature: 0.4,
        stream: true,
      }),
    });

    if (!response.ok) {`;

if (targetPattern.test(content)) {
    content = content.replace(targetPattern, replacement);
    fs.writeFileSync(path, content);
    console.log('Successfully fixed OpenAI block');
} else {
    console.log('Pattern not found. Checking content around line 147...');
    const lines = content.split(/\r?\n/);
    console.log('LINE 147:', JSON.stringify(lines[146]));
    console.log('LINE 148:', JSON.stringify(lines[147]));
}
