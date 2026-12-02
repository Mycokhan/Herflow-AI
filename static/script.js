const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const messagesContainer = document.getElementById("messagesContainer");
const welcomeScreen = document.getElementById("welcomeScreen");
const sendBtn = document.getElementById("sendBtn");

const newChatBtn = document.getElementById("newChatBtn");
const menuBtn = document.getElementById("menuBtn");
const sidebar = document.getElementById("sidebar");
const chatHistory = document.getElementById("chatHistory");

// PAGE NAVIGATION
const navItems = document.querySelectorAll(".nav-item[data-view]");
const topbarTitle = document.getElementById("topbarTitle");

const chatArea = document.getElementById("chatArea");
const chatFooter = document.querySelector(".chat-footer");

const aboutView = document.getElementById("aboutView");
const informationView = document.getElementById("informationView");

const embeddedConfig = window.HERFLOW_AI_EMBED || null;
const embeddedMode = Boolean(
    embeddedConfig &&
    typeof embeddedConfig.parentOrigin === "string"
);
let tokenRequestNumber = 0;

const STORAGE_KEY = "herflow_conversations";
const MIN_TYPING_TIME = 1500;

let conversations = loadConversations();
let currentConversationId = null;
let isSending = false;

function requestEmbeddedToken() {
    return new Promise((resolve, reject) => {
        const requestId = `${Date.now()}-${++tokenRequestNumber}`;
        const timeout = window.setTimeout(() => {
            window.removeEventListener("message", handleTokenResponse);
            reject(new Error("HERFLOW_AUTH_REQUIRED"));
        }, 5000);

        function handleTokenResponse(event) {
            const data = event.data;
            if (
                event.origin !== embeddedConfig.parentOrigin ||
                event.source !== window.parent ||
                !data ||
                data.type !== "HERFLOW_AI_TOKEN_RESPONSE" ||
                data.requestId !== requestId
            ) {
                return;
            }

            window.clearTimeout(timeout);
            window.removeEventListener("message", handleTokenResponse);
            if (typeof data.token === "string" && data.token.length > 0) {
                resolve(data.token);
            } else if (data.error === "unavailable") {
                reject(new Error("HERFLOW_AI_UNAVAILABLE"));
            } else {
                reject(new Error("HERFLOW_AUTH_REQUIRED"));
            }
        }

        window.addEventListener("message", handleTokenResponse);
        window.parent.postMessage(
            {
                type: "HERFLOW_AI_TOKEN_REQUEST",
                requestId
            },
            embeddedConfig.parentOrigin
        );
    });
}

window.addEventListener("message", function(event) {
    const data = event.data;
    if (
        !embeddedMode ||
        event.origin !== embeddedConfig.parentOrigin ||
        event.source !== window.parent ||
        !data ||
        data.type !== "HERFLOW_AI_SUGGESTED_QUESTION" ||
        typeof data.question !== "string"
    ) {
        return;
    }

    const question = data.question.trim();
    if (!question || question.length > 500) return;

    messageInput.value = question;
    sendMessage(question);
});

if (embeddedMode) {
    window.parent.postMessage(
        { type: "HERFLOW_AI_EMBED_READY" },
        embeddedConfig.parentOrigin
    );
}


// ========================================
// PAGE NAVIGATION
// ========================================

function showPage(viewName) {

    // Hide informational pages first
    aboutView.hidden = true;
    informationView.hidden = true;

    if (viewName === "assistant") {

        chatArea.style.display = "block";
        chatFooter.style.display = "block";

        topbarTitle.textContent = "HERFLOW AI Assistant";

    } else if (viewName === "about") {

        chatArea.style.display = "none";
        chatFooter.style.display = "none";

        aboutView.hidden = false;

        topbarTitle.textContent = "About HERFLOW";

    } else if (viewName === "information") {

        chatArea.style.display = "none";
        chatFooter.style.display = "none";

        informationView.hidden = false;

        topbarTitle.textContent = "Health Information";

    }

    // Update active navigation item
    navItems.forEach(item => {

        item.classList.toggle(
            "active",
            item.dataset.view === viewName
        );

    });

    // Close sidebar on mobile
    if (window.innerWidth <= 850) {
        sidebar.classList.remove("open");
    }

    // Reset page scroll
    const mainContent = document.querySelector(".main-content");

    if (mainContent) {
        mainContent.scrollTop = 0;
    }

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });
}


// NAVIGATION BUTTON EVENTS
navItems.forEach(item => {

    item.addEventListener("click", function() {

        showPage(this.dataset.view);

    });

});


// LOAD SAVED CONVERSATIONS
function loadConversations() {

    if (embeddedMode) {
        return [];
    }

    try {

        const saved = localStorage.getItem(STORAGE_KEY);
        const data = saved ? JSON.parse(saved) : [];

        return Array.isArray(data) ? data : [];

    } catch (error) {

        console.error("History loading error:", error);

        return [];

    }
}


// SAVE CONVERSATIONS
function saveConversations() {

    if (embeddedMode) {
        return;
    }

    try {

        localStorage.setItem(
            STORAGE_KEY,
            JSON.stringify(conversations)
        );

    } catch (error) {

        console.error("History saving error:", error);

    }
}


// GENERATE ID
function generateId() {

    return window.crypto?.randomUUID
        ? crypto.randomUUID()
        : Date.now().toString() + Math.random().toString(36).slice(2);

}


// GET CURRENT CONVERSATION
function getCurrentConversation() {

    return conversations.find(
        item => item.id === currentConversationId
    );

}


// GET CONVERSATION BY ID
function getConversationById(id) {

    return conversations.find(item => item.id === id);

}


// CREATE CONVERSATION
function createConversation() {

    const conversation = {

        id: generateId(),

        title: "New conversation",

        messages: [],

        updatedAt: new Date().toISOString()

    };

    conversations.unshift(conversation);

    currentConversationId = conversation.id;

    saveConversations();

    renderChatHistory();

    return conversation;

}


// UPDATE CONVERSATION TITLE
function updateConversationTitle(conversation) {

    const firstQuestion = conversation.messages.find(
        item => item.sender === "user"
    );

    if (firstQuestion) {

        conversation.title =
            firstQuestion.text.length > 35
                ? firstQuestion.text.substring(0, 35) + "..."
                : firstQuestion.text;

    }

}


// SAVE MESSAGE
function saveMessage(
    sender,
    text,
    metadata = {},
    conversationId = currentConversationId
) {

    const conversation = getConversationById(conversationId);

    if (!conversation) return;

    conversation.messages.push({

        sender,

        text,

        category: metadata.category || null,

        source: metadata.source || null,

        timestamp: new Date().toISOString()

    });

    conversation.updatedAt = new Date().toISOString();

    updateConversationTitle(conversation);

    conversations.sort((a, b) =>
        new Date(b.updatedAt) - new Date(a.updatedAt)
    );

    saveConversations();

    renderChatHistory();

}


// SCROLL TO BOTTOM
function scrollToBottom() {

    const chatArea = document.getElementById("chatArea");

    if (chatArea) {

        chatArea.scrollTop = chatArea.scrollHeight;

    }

}


// SHOW CHAT
function showChat() {

    welcomeScreen.style.display = "none";

    messagesContainer.style.display = "block";

}


// FORMAT CATEGORY NAME
function formatCategory(category) {

    if (!category) return "";

    return String(category)

        .replace(/_/g, " ")

        .replace(/\b\w/g, letter => letter.toUpperCase());

}


// SAFE INLINE TEXT FORMATTER
function formatInlineText(container, text) {

    const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;

    const parts = String(text).split(pattern);

    parts.forEach(part => {

        if (!part) return;

        if (part.startsWith("**") && part.endsWith("**")) {

            const strong = document.createElement("strong");

            strong.textContent = part.slice(2, -2);

            container.appendChild(strong);

        } else if (
            part.startsWith("*") &&
            part.endsWith("*")
        ) {

            const italic = document.createElement("em");

            italic.textContent = part.slice(1, -1);

            container.appendChild(italic);

        } else {

            container.appendChild(
                document.createTextNode(part)
            );

        }

    });

}


// FORMAT AI RESPONSE
function formatResponse(element, text) {

    const lines = String(text).replace(/\r\n/g, "\n").split("\n");

    let currentList = null;

    let currentListType = null;


    function closeList() {

        currentList = null;

        currentListType = null;

    }


    function createParagraph(content) {

        const paragraph = document.createElement("p");

        formatInlineText(paragraph, content);

        element.appendChild(paragraph);

    }


    lines.forEach(line => {

        const trimmed = line.trim();

        if (!trimmed) {

            closeList();

            return;

        }


        // HEADINGS
        const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);

        if (headingMatch) {

            closeList();

            const heading = document.createElement(
                headingMatch[1].length === 1 ? "h3" : "h4"
            );

            formatInlineText(heading, headingMatch[2]);

            element.appendChild(heading);

            return;

        }


        // UNORDERED LIST
        const bulletMatch = trimmed.match(/^[-*•]\s+(.+)$/);

        if (bulletMatch) {

            if (currentListType !== "ul") {

                closeList();

                currentList = document.createElement("ul");

                currentListType = "ul";

                element.appendChild(currentList);

            }

            const item = document.createElement("li");

            formatInlineText(item, bulletMatch[1]);

            currentList.appendChild(item);

            return;

        }


        // ORDERED LIST
        const numberedMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);

        if (numberedMatch) {

            if (currentListType !== "ol") {

                closeList();

                currentList = document.createElement("ol");

                currentListType = "ol";

                element.appendChild(currentList);

            }

            const item = document.createElement("li");

            formatInlineText(item, numberedMatch[1]);

            currentList.appendChild(item);

            return;

        }

        closeList();

        createParagraph(trimmed);

    });

}


// DISPLAY SOURCE
function createSourceElement(source) {

    if (!source) return null;

    const wrapper = document.createElement("div");

    wrapper.className = "message-source";

    const label = document.createElement("strong");

    label.textContent = "Source:";

    wrapper.appendChild(label);

    const sourceText = String(source).trim();

    if (/^https?:\/\/\S+$/i.test(sourceText)) {

        try {

            const url = new URL(sourceText);

            if (url.protocol === "http:" || url.protocol === "https:") {

                const link = document.createElement("a");

                link.href = url.href;

                link.textContent = sourceText;

                link.target = "_blank";

                link.rel = "noopener noreferrer";

                wrapper.appendChild(link);

                return wrapper;

            }

        } catch (error) {

            console.warn("Invalid source URL:", error);

        }

    }

    const text = document.createElement("span");

    text.textContent = sourceText;

    wrapper.appendChild(text);

    return wrapper;

}


// DISPLAY MESSAGE
function addMessage(sender, text, metadata = {}) {

    showChat();

    const message = document.createElement("div");

    message.className = `message ${sender}`;

    const avatar = document.createElement("div");

    avatar.className = "message-avatar";

    avatar.textContent = sender === "user" ? "Y" : "H";

    const content = document.createElement("div");

    content.className = "message-content";

    const name = document.createElement("div");

    name.className = "message-name";

    name.textContent = sender === "user"
        ? "YOU"
        : "HERFLOW AI";

    content.appendChild(name);


    // CATEGORY BADGE
    if (sender === "assistant" && metadata.category) {

        const badge = document.createElement("div");

        badge.className = "category-badge";

        badge.textContent = formatCategory(metadata.category);

        content.appendChild(badge);

    }


    // MESSAGE TEXT
    const messageText = document.createElement("div");

    messageText.className = "message-text";

    if (sender === "assistant") {

        formatResponse(messageText, text);

    } else {

        messageText.textContent = text;

    }

    content.appendChild(messageText);


    // SOURCE INFORMATION
    if (sender === "assistant" && metadata.source) {

        const sourceElement = createSourceElement(metadata.source);

        if (sourceElement) {

            content.appendChild(sourceElement);

        }

    }

    message.appendChild(avatar);

    message.appendChild(content);

    messagesContainer.appendChild(message);

    scrollToBottom();

}


// DISPLAY SAVED CONVERSATION
function renderConversation(conversation) {

    messagesContainer.innerHTML = "";

    if (
        !conversation ||
        !conversation.messages ||
        conversation.messages.length === 0
    ) {

        messagesContainer.style.display = "none";

        welcomeScreen.style.display = "block";

        return;

    }

    showChat();

    conversation.messages.forEach(item => {

        addMessage(item.sender, item.text, {

            category: item.category,

            source: item.source

        });

    });

    scrollToBottom();

}


// DELETE ONE CONVERSATION
function deleteConversation(id) {

    const conversation = getConversationById(id);

    if (!conversation) return;

    const confirmed = window.confirm(
        `Are you sure you want to delete "${conversation.title}"? This action cannot be undone.`
    );

    if (!confirmed) return;

    conversations = conversations.filter(
        item => item.id !== id
    );

    if (currentConversationId === id) {

        currentConversationId = null;

        messagesContainer.innerHTML = "";

        messagesContainer.style.display = "none";

        welcomeScreen.style.display = "block";

        messageInput.value = "";

        messageInput.style.height = "auto";

    }

    saveConversations();

    renderChatHistory();

}


// DELETE ALL CONVERSATIONS
function deleteAllConversations() {

    const savedConversations = conversations.filter(
        item => item.messages && item.messages.length > 0
    );

    if (savedConversations.length === 0) return;

    const confirmed = window.confirm(
        "Are you sure you want to delete ALL conversations? This action cannot be undone."
    );

    if (!confirmed) return;

    conversations = [];

    currentConversationId = null;

    messagesContainer.innerHTML = "";

    messagesContainer.style.display = "none";

    welcomeScreen.style.display = "block";

    messageInput.value = "";

    messageInput.style.height = "auto";

    saveConversations();

    renderChatHistory();

}


// RENDER CHAT HISTORY
function renderChatHistory() {

    chatHistory.innerHTML = "";

    const savedConversations = conversations.filter(
        item => item.messages && item.messages.length > 0
    );

    if (savedConversations.length === 0) {

        const empty = document.createElement("div");

        empty.className = "history-empty";

        empty.textContent = "No conversations yet";

        chatHistory.appendChild(empty);

        return;

    }


    // HISTORY LIST
    savedConversations.forEach(conversation => {

        const row = document.createElement("div");

        row.className = "history-row";

        if (conversation.id === currentConversationId) {

            row.classList.add("active");

        }


        // OPEN CHAT BUTTON
        const button = document.createElement("button");

        button.type = "button";

        button.className = "history-item";

        button.textContent = conversation.title;

        button.title = conversation.title;

        if (conversation.id === currentConversationId) {

            button.classList.add("active");

        }

        button.addEventListener("click", () => {

            openConversation(conversation.id);

        });


        // DELETE BUTTON
        const deleteButton = document.createElement("button");

        deleteButton.type = "button";

        deleteButton.className = "delete-chat-btn";

        deleteButton.textContent = "×";

        deleteButton.title = "Delete conversation";

        deleteButton.setAttribute(
            "aria-label",
            `Delete ${conversation.title}`
        );

        deleteButton.addEventListener("click", event => {

            event.stopPropagation();

            deleteConversation(conversation.id);

        });

        row.appendChild(button);

        row.appendChild(deleteButton);

        chatHistory.appendChild(row);

    });


    // CLEAR ALL BUTTON
    const clearAllButton = document.createElement("button");

    clearAllButton.type = "button";

    clearAllButton.className = "clear-history-btn";

    clearAllButton.textContent = "Clear all conversations";

    clearAllButton.addEventListener(
        "click",
        deleteAllConversations
    );

    chatHistory.appendChild(clearAllButton);

}


// OPEN OLD CONVERSATION
function openConversation(id) {

    const conversation = getConversationById(id);

    if (!conversation) return;

    // Return to assistant page
    showPage("assistant");

    currentConversationId = id;

    renderConversation(conversation);

    renderChatHistory();

    if (window.innerWidth <= 850) {

        sidebar.classList.remove("open");

    }

    messageInput.focus();

}


// TYPING INDICATOR
function addTypingIndicator() {

    const typing = document.createElement("div");

    typing.className = "typing";

    typing.id = "typingIndicator";

    const label = document.createElement("span");

    label.textContent = "HERFLOW AI is thinking";

    const dots = document.createElement("div");

    dots.className = "typing-dots";

    for (let i = 0; i < 3; i++) {

        const dot = document.createElement("span");

        dots.appendChild(dot);

    }

    typing.appendChild(label);

    typing.appendChild(dots);

    messagesContainer.appendChild(typing);

    scrollToBottom();

}


// KEEP TYPING ANIMATION VISIBLE FOR AT LEAST 1.5 SECONDS
async function maintainMinimumTypingTime(startTime) {

    const elapsedTime = Date.now() - startTime;

    const remainingTime = MIN_TYPING_TIME - elapsedTime;

    if (remainingTime > 0) {

        await new Promise(resolve => {

            setTimeout(resolve, remainingTime);

        });

    }

}


// REMOVE TYPING INDICATOR
function removeTypingIndicator() {

    const typing = document.getElementById("typingIndicator");

    if (typing) {

        typing.remove();

    }

}


// SEND MESSAGE
async function sendMessage(question) {

    question = question.trim();

    if (!question || isSending) return;

    // Always open assistant when sending a question
    showPage("assistant");

    isSending = true;

    if (!currentConversationId) {

        createConversation();

    }

    const requestConversationId = currentConversationId;

    addMessage("user", question);

    saveMessage(
        "user",
        question,
        {},
        requestConversationId
    );

    messageInput.value = "";

    messageInput.style.height = "auto";

    sendBtn.disabled = true;

    addTypingIndicator();

    const typingStartTime = Date.now();

    try {

        const headers = {
            "Content-Type": "application/json"
        };
        if (embeddedMode) {
            headers.Authorization = `Bearer ${await requestEmbeddedToken()}`;
        }

        const response = await fetch("/chat", {

            method: "POST",

            headers,

            body: JSON.stringify({

                message: question

            })

        });

        const data = await response.json();

        await maintainMinimumTypingTime(typingStartTime);

        removeTypingIndicator();

        if (!response.ok || !data.success) {

            throw new Error(
                data.reply || "Something went wrong."
            );

        }

        const assistantReply =
            data.reply || "I could not generate a response.";

        const metadata = {

            category: data.category || data.predicted_category || null,

            source: data.source || null

        };


        // SAVE RESPONSE EVEN IF USER SWITCHES CHATS
        saveMessage(
            "assistant",
            assistantReply,
            metadata,
            requestConversationId
        );

        if (currentConversationId === requestConversationId) {

            addMessage(
                "assistant",
                assistantReply,
                metadata
            );

        }

    } catch (error) {

        await maintainMinimumTypingTime(typingStartTime);

        removeTypingIndicator();

        console.error("HERFLOW AI Error:", error);

        const errorMessage = embeddedMode
            ? (
                error.message === "HERFLOW_AUTH_REQUIRED"
                    ? "Tafadhali ingia tena kwenye HERFLOW ili kuendelea."
                    : "HERFLOW AI haipatikani kwa sasa. Tafadhali jaribu tena baadaye."
            )
            : (
                error.message === "Failed to fetch"
                    ? "Unable to connect to HERFLOW AI. Please check your connection and try again."
                    : "Sorry, something went wrong while processing your question. Please try again."
            );

        saveMessage(
            "assistant",
            errorMessage,
            {},
            requestConversationId
        );

        if (currentConversationId === requestConversationId) {

            addMessage("assistant", errorMessage);

        }

    } finally {

        isSending = false;

        sendBtn.disabled = false;

        messageInput.focus();

    }

}


// ========================================
// FORM SUBMISSION
// ========================================

chatForm.addEventListener("submit", function(event) {

    event.preventDefault();

    sendMessage(messageInput.value);

});


// ========================================
// SUGGESTION CARDS
// ========================================

document.querySelectorAll(".suggestion-card").forEach(button => {

    button.addEventListener("click", function() {

        sendMessage(this.dataset.question);

    });

});


// ========================================
// HEALTH INFORMATION TOPIC BUTTONS
// ========================================

document.querySelectorAll(".ask-topic-btn").forEach(button => {

    button.addEventListener("click", function() {

        const question = this.dataset.question;

        if (!question) return;

        showPage("assistant");

        sendMessage(question);

    });

});


// ========================================
// NEW CONVERSATION
// ========================================

newChatBtn.addEventListener("click", function() {

    // Return to assistant page
    showPage("assistant");

    currentConversationId = null;

    messagesContainer.innerHTML = "";

    messagesContainer.style.display = "none";

    welcomeScreen.style.display = "block";

    messageInput.value = "";

    messageInput.style.height = "auto";

    renderChatHistory();

    if (window.innerWidth <= 850) {

        sidebar.classList.remove("open");

    }

    messageInput.focus();

});


// ========================================
// MOBILE MENU
// ========================================

menuBtn.addEventListener("click", function() {

    sidebar.classList.toggle("open");

});


// CLOSE SIDEBAR WHEN CLICKING OUTSIDE
document.addEventListener("click", function(event) {

    if (

        window.innerWidth <= 850 &&

        sidebar.classList.contains("open") &&

        !sidebar.contains(event.target) &&

        !menuBtn.contains(event.target)

    ) {

        sidebar.classList.remove("open");

    }

});


// ========================================
// AUTO RESIZE TEXTAREA
// ========================================

messageInput.addEventListener("input", function() {

    this.style.height = "auto";

    this.style.height =
        Math.min(this.scrollHeight, 100) + "px";

});


// ========================================
// ENTER TO SEND
// ========================================

messageInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        chatForm.requestSubmit();

    }

});


// ========================================
// INITIALIZE
// ========================================

renderChatHistory();

showPage("assistant");