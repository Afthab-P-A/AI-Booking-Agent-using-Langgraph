import streamlit as st
import json
import os
from typing import Optional, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
import dateparser
import pandas as pd
import datetime
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser


load_dotenv()
# Initialize LLM
try:
    llm = ChatGroq(model="llama-3.1-8b-instant")
except Exception as e:
    llm = None
    st.warning("LLM initialization failed (ChatGroq). LLM features will be partially disabled.")
# Stub LLM for testing without actual LLM    
    class _StubResp:
        def __init__(self, content):
            self.content = content
    class _StubLLM:
        def invoke(self, prompt):
            return _StubResp("Okay.")
    llm = _StubLLM()


# CALENDAR_FILE = "Calendar.json"  
STAFF_FILE = "Staff.json"
SERVICES_FILE = "Services.json"
CUSTOMERS_FILE = "Customers.json"
BOOKINGS_FILE = "Bookings.json"

def load_data(file_path, default=None):
    if default is None:
        default = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except Exception:
                return default
    else:
        with open(file_path, 'w', encoding='utf-8') as f: 
            json.dump(default, f, indent=4) 
        return default

def save_data(file_path, data):
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)


staff = load_data(STAFF_FILE, default=[])
services = load_data(SERVICES_FILE, default=[])
customers = load_data(CUSTOMERS_FILE, default=[])
bookings = load_data(BOOKINGS_FILE, default=[])


DT_FORMAT = "%Y-%m-%d %H:%M"
def normalize_dt(obj):
    """Return '%Y-%m-%d %H:%M' string for a datetime or string input, or None."""
    if isinstance(obj, datetime.datetime):
        return obj.strftime(DT_FORMAT)
    if isinstance(obj, str):
        parsed = dateparser.parse(obj, settings={'PREFER_DATES_FROM':'future'})
        if parsed:
            return parsed.strftime(DT_FORMAT)
    return None


class Intent(BaseModel):
    intent: str = Field(description="The user's intent: book, delete, update, greet, list_services, confirm, deny, or other")
    customer_name: Optional[str] = Field(None, description="Customer's name")
    service: Optional[str] = Field(None, description="Service requested")
    time: Optional[str] = Field(None, description="Requested time")
    new_time: Optional[str] = Field(None, description="New time for update")
    booking_id: Optional[int] = Field(None, description="Booking ID for delete or update")


class State(TypedDict):
    messages: List  
    intent: str
    customer_name: str
    service: str
    requested_time: str
    new_time: str
    booking_id: int
    slot_available: bool
    assigned_staff: str
    slot_status: str
    pending_confirmation: bool
    pending_action: str
    original_time: Optional[str]
    preferred_staff: Optional[str]
    is_existing_customer: Optional[bool]
    booking_confirmed: bool


def intent_parser(state: State):
    """
    Use the LLM with a PydanticOutputParser to extract intent & parameters.
    Fallbacks to conservative defaults if LLM fails.
    """
    
    if not state.get("messages"):
        state["messages"] = []

    parser = PydanticOutputParser(pydantic_object=Intent)
    prompt = PromptTemplate(
        template="Based on the conversation history: {history}\nLast message: {message}\n"
                 "Extract the intent and parameters.\nIf the message is affirmation like 'yes', 'ok','okay' set intent = 'confirm'\n"
                 "If negation 'no', set intent = 'deny'\nIf greeting 'hi','hello', set intent = 'greet'\n"
                 "If asking for list, set intent = 'list_services'\nIf providing info after ask, keep intent 'book' and update parameters.\n"
                 "{format_instructions}",
        input_variables=["history", "message"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    try:
        chain_input = {
            "history": "\n".join([m.content for m in state["messages"][-6:-1] if hasattr(m, "content")]),
            "message": state["messages"][-1].content if state["messages"] else ""
        }
        
        prompt_text = prompt.format(**chain_input)
        llm_resp = llm.invoke(prompt_text)
        
        raw_text = getattr(llm_resp, "content", str(llm_resp))
        
        parsed = parser.parse(raw_text)
    except Exception as e:
        
        text = state["messages"][-1].content.lower() if state.get("messages") else ""
        simple_intent = "other"
        if any(x in text for x in ["book", "appointment", "reserve"]):
            simple_intent = "book"
        elif any(x in text for x in ["yes", "confirm", "ok"]):
            simple_intent = "confirm"
        elif any(x in text for x in ["no", "don't", "dont"]):
            simple_intent = "deny"
        elif any(x in text for x in ["hi", "hello", "hey"]):
            simple_intent = "greet"
        elif any(x in text for x in ["list", "services", "what do you offer"]):
            simple_intent = "list_services"
        parsed = Intent(intent=simple_intent)

    
    state["intent"] = parsed.intent
    state["customer_name"] = parsed.customer_name or state.get("customer_name", "")
    state["service"] = parsed.service or state.get("service", "")
    if parsed.time:
        nt = normalize_dt(parsed.time)
        if nt:
            state["requested_time"] = nt
    if parsed.new_time:
        nt2 = normalize_dt(parsed.new_time)
        if nt2:
            state["new_time"] = nt2
    state["booking_id"] = parsed.booking_id or state.get("booking_id", 0)
    state["messages"].append(AIMessage(content=f"Intent parsed: {state['intent']}"))
    return state

def check_customer(state: State):
    """Check if customer exists in Customers.json and populate preferred_staff."""
    global customers
    customers = load_data(CUSTOMERS_FILE, default=[])
    name = state.get("customer_name") or ""
    if name:
        found = next((c for c in customers if c.get("name", "").lower() == name.lower()), None)
        if found:
            state["preferred_staff"] = found.get("preferred_staff", "")
            state["is_existing_customer"] = True
        else:
            state["preferred_staff"] = ""
            state["is_existing_customer"] = False
        state["messages"].append(AIMessage(content=f"Customer is {'existing' if state['is_existing_customer'] else 'new'}"))
    else:
        state["is_existing_customer"] = False
    return state

def check_slot(state: State):
    """Validate requested_time and suggest nearest available slot if conflict."""
    global bookings
    bookings = load_data(BOOKINGS_FILE, default=[])
    requested = state.get("requested_time", "")
    if not requested:
        state["slot_status"] = "No time specified."
        state["slot_available"] = False
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    parsed = normalize_dt(requested)
    if not parsed:
        state["slot_status"] = "Invalid time format."
        state["slot_available"] = False
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    state["requested_time"] = parsed
    
    conflict = any(b.get('time') == parsed for b in bookings)
    if conflict:
        
        parsed_dt = datetime.datetime.strptime(parsed, DT_FORMAT)
        new_dt = parsed_dt + datetime.timedelta(hours=1)
        
        attempts = 0
        while attempts < 24 and any(b.get('time') == new_dt.strftime(DT_FORMAT) for b in bookings):
            new_dt += datetime.timedelta(hours=1)
            attempts += 1
        suggested = new_dt.strftime(DT_FORMAT)
        state["original_time"] = parsed
        state["requested_time"] = suggested
        state["slot_status"] = f"Original time not available, suggesting {state['requested_time']} instead."
        state["slot_available"] = True
        state["pending_confirmation"] = True
        state["pending_action"] = "confirm_time"
    else:
        state["slot_status"] = f"Slot at {state['requested_time']} is available."
        state["slot_available"] = True
        state["pending_confirmation"] = False
        state["pending_action"] = ""
    state["messages"].append(AIMessage(content=state["slot_status"]))
    return state

def assign_staff(state: State):
    """Pick an available staff for the requested_time. Honor preferred_staff if available."""
    global staff
    staff = load_data(STAFF_FILE, default=[])
    requested = state.get("requested_time")
    if not requested:
        state["slot_status"] = "No requested time to assign staff."
        state["assigned_staff"] = ""
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    pref = (state.get("preferred_staff") or "").strip()
    
    available_staff = []
    for s in staff:
        schedule = s.get("schedule") or []
        
        if requested not in schedule:
            
            staff_services = s.get("services", [])
            if not staff_services or (state.get("service") in staff_services):
                available_staff.append(s)

    assigned = None
    if pref:
        for s in available_staff:
            if s.get("name", "").lower() == pref.lower():
                assigned = s.get("name")
                break
    if not assigned and available_staff:
        assigned = available_staff[0].get("name")
    if assigned:
        state["assigned_staff"] = assigned
        state["messages"].append(AIMessage(content=f"Assigned staff: {state['assigned_staff']}"))
        state["pending_confirmation"] = True
        state["pending_action"] = "confirm_booking"
    else:
        state["assigned_staff"] = ""
        state["slot_status"] = "No staff available."
        state["messages"].append(AIMessage(content=state["slot_status"]))
    return state

def add_booking(state: State):
    """Add booking to Bookings.json and update Staff schedule & Customers."""
    global bookings, staff, customers
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])
    customers = load_data(CUSTOMERS_FILE, default=[])

    if state.get("slot_available") and state.get("assigned_staff"):
        name = state.get("customer_name") or "Unknown"
        
        found = next((c for c in customers if c.get("name","").lower() == name.lower()), None)
        if not found:
            new_c = {"name": name, "preferred_staff": state.get("assigned_staff", "")}
            customers.append(new_c)
        else:
            found["preferred_staff"] = state.get("assigned_staff", "")

        save_data(CUSTOMERS_FILE, customers)

        new_id = (max((b.get("id", 0) for b in bookings), default=0) + 1)
        new_booking = {
            "id": new_id,
            "customer_name": name,
            "service": state.get("service", ""),
            "time": state.get("requested_time", ""),
            "staff": state.get("assigned_staff", "")
        }
        bookings.append(new_booking)
        save_data(BOOKINGS_FILE, bookings)

        for s in staff:
            if s.get("name", "") == state.get("assigned_staff", ""):
                s_schedule = s.get("schedule") or []
                s_schedule.append(state.get("requested_time", ""))
                s["schedule"] = s_schedule
                break
        save_data(STAFF_FILE, staff)

        state["booking_confirmed"] = True
        state["pending_confirmation"] = False
        state["pending_action"] = ""
        state["messages"].append(AIMessage(content="Booking added successfully."))
    else:
        state["messages"].append(AIMessage(content="Cannot add booking - slot or staff missing."))
    return state

def delete_booking(state: State):
    """Delete booking by id or by customer+time."""
    global bookings, staff
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])

    removed_time = None
    removed_staff = None
    found = False

    if state.get("booking_id"):
        bi = state["booking_id"]
        for i, b in enumerate(bookings):
            if b.get("id") == bi:
                removed_time = b.get("time")
                removed_staff = b.get("staff")
                del bookings[i]
                found = True
                break
    else:
        name = state.get("customer_name", "")
        time = state.get("requested_time", "")
        if time:
            
            time = normalize_dt(time)
        for i, b in enumerate(bookings):
            if b.get("customer_name", "").lower() == name.lower() and (not time or b.get("time") == time):
                removed_time = b.get("time")
                removed_staff = b.get("staff")
                del bookings[i]
                found = True
                break

    if found:
        
        for s in staff:
            if s.get("name") == removed_staff:
                s_schedule = s.get("schedule") or []
                if removed_time in s_schedule:
                    s_schedule.remove(removed_time)
                    s["schedule"] = s_schedule
                break
        save_data(STAFF_FILE, staff)
        save_data(BOOKINGS_FILE, bookings)
        state["messages"].append(AIMessage(content="Booking deleted successfully."))
    else:
        state["messages"].append(AIMessage(content="Booking not found."))
    return state

def update_booking(state: State):
    """Update booking time by booking_id or by customer+old time -> new_time."""
    global bookings, staff
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])

    if not state.get("new_time"):
        state["messages"].append(AIMessage(content="No new time specified for update."))
        return state

    new_norm = normalize_dt(state["new_time"])
    if not new_norm:
        state["messages"].append(AIMessage(content="Invalid new time format."))
        return state
    state["new_time"] = new_norm


    target = None
    if state.get("booking_id"):
        for b in bookings:
            if b.get("id") == state["booking_id"]:
                target = b
                break
    else:
        for b in bookings:
            if b.get("customer_name", "").lower() == state.get("customer_name", "").lower() and b.get("time") == state.get("requested_time"):
                target = b
                break

    if not target:
        state["messages"].append(AIMessage(content="Booking not found for update."))
        return state

    old_time = target.get("time")
    old_staff = target.get("staff")

    if any(b.get("time") == new_norm and b.get("id") != target.get("id") for b in bookings):
        state["messages"].append(AIMessage(content="Requested new time conflicts with existing booking."))
        return state

    state["requested_time"] = new_norm
    state = assign_staff(state)
    if not state.get("assigned_staff"):
        state["messages"].append(AIMessage(content="No staff available for new time."))
        state["requested_time"] = old_time
        return state

    
    target["time"] = new_norm
    target["staff"] = state["assigned_staff"]
    
    for s in staff:
        s_schedule = s.get("schedule") or []
        if s.get("name") == old_staff and old_time in s_schedule:
            s_schedule.remove(old_time)
            s["schedule"] = s_schedule
        if s.get("name") == state["assigned_staff"]:
            s_schedule = s.get("schedule") or []
            s_schedule.append(new_norm)
            s["schedule"] = s_schedule
    save_data(STAFF_FILE, staff)
    save_data(BOOKINGS_FILE, bookings)
    state["messages"].append(AIMessage(content="Booking updated successfully."))
    return state

def generate_response(state: State):
    """Produce the final user-friendly response based on state."""
    global services
    services = load_data(SERVICES_FILE, default=[s.get("name","") for s in services])  # reload
    services_list = [s.get("name", "") for s in services] if isinstance(services, list) else services
    response_text = ""

    if state.get("intent") in ["greet", "list_services"]:
        response_text = f"Hi! What service are you looking for? Available services:\n- " + "\n- ".join(services_list)
    elif state.get("intent") == "book" and state.get("service") and state.get("service") not in services_list:
        response_text = f"Invalid service '{state.get('service')}'. Available services: {', '.join(services_list)}"
    elif not state.get("customer_name") and state.get("intent") == "book":
        response_text = "Please provide your name for the booking."
    elif state.get("pending_confirmation"):
        if state.get("pending_action") == "confirm_time":
            response_text = f"The original time is not available. Are you okay with {state.get('requested_time')}?"
        elif state.get("pending_action") == "confirm_booking":
            response_text = f"Okay, can I book {state.get('service')} with {state.get('assigned_staff')} at {state.get('requested_time')}?"
    elif state.get("booking_confirmed"):
        response_text = f"Thank you for choosing us. Booking details: Service - {state.get('service')}, Time - {state.get('requested_time')}, Staff - {state.get('assigned_staff')}"
        state["booking_confirmed"] = False  # Reset
    else:
        
        try:
            prompt_text = f"Generate a user-friendly response based on the state: intent={state.get('intent')}, status={state.get('slot_status')}"
            resp = llm.invoke(prompt_text)
            response_text = getattr(resp, "content", str(resp))
        except Exception:
            response_text = state.get("slot_status") or "Okay. How can I help?"

    state["messages"].append(AIMessage(content=response_text))
    return state


def route_intent(state: State):
    if state.get("pending_confirmation"):
        if state.get("intent") == "confirm":
            if state.get("pending_action") == "confirm_time":
                state["pending_confirmation"] = False
                state["pending_action"] = ""
                return "assign_staff"
            elif state.get("pending_action") == "confirm_booking":
                state["pending_confirmation"] = False
                state["pending_action"] = ""
                return "add_booking"
        elif state.get("intent") == "deny":
            state["pending_confirmation"] = False
            state["pending_action"] = ""
            if state.get("original_time"):
                state["requested_time"] = state["original_time"]
                state["original_time"] = None
            return "generate_response"

    if state.get("intent") == "book":
        return "check_customer"
    elif state.get("intent") == "delete":
        return "delete_booking"
    elif state.get("intent") == "update":
        return "update_booking"
    elif state.get("intent") in ["greet", "list_services"]:
        return "generate_response"
    else:
        return "generate_response"

def route_after_customer(state: State):
    if not state.get("customer_name") or state.get("service") not in [s.get("name", "") for s in load_data(SERVICES_FILE, default=[])]:
        return "generate_response"
    return "check_slot"


graph_builder = StateGraph(State)
graph_builder.add_node("intent_parser", intent_parser)
graph_builder.add_node("check_customer", check_customer)
graph_builder.add_node("check_slot", check_slot)
graph_builder.add_node("assign_staff", assign_staff)
graph_builder.add_node("add_booking", add_booking)
graph_builder.add_node("delete_booking", delete_booking)
graph_builder.add_node("update_booking", update_booking)
graph_builder.add_node("generate_response", generate_response)

graph_builder.add_edge(START, "intent_parser")
graph_builder.add_conditional_edges(
    "intent_parser",
    route_intent,
    {
        "check_customer": "check_customer",
        "delete_booking": "delete_booking",
        "update_booking": "update_booking",
        "generate_response": "generate_response",
        "assign_staff": "assign_staff",
        "add_booking": "add_booking"
    }
)
graph_builder.add_conditional_edges(
    "check_customer",
    route_after_customer,
    {"generate_response": "generate_response", "check_slot": "check_slot"}
)
graph_builder.add_edge("check_slot", "assign_staff")
graph_builder.add_edge("assign_staff", "generate_response")
graph_builder.add_edge("add_booking", "generate_response")
graph_builder.add_edge("delete_booking", "generate_response")
graph_builder.add_edge("update_booking", "generate_response")
graph_builder.add_edge("generate_response", END)

compiled_graph = graph_builder.compile()


st.title("AI Booking Agent (Streamlit Prototype)")


if "chat_state" not in st.session_state:
    st.session_state.chat_state = {
        "messages": [],
        "intent": "",
        "customer_name": "",
        "service": "",
        "requested_time": "",
        "new_time": "",
        "booking_id": 0,
        "slot_available": False,
        "assigned_staff": "",
        "slot_status": "",
        "pending_confirmation": False,
        "pending_action": "",
        "original_time": None,
        "preferred_staff": None,
        "is_existing_customer": None,
        "booking_confirmed": False
    }

msg = st.text_area("Enter your message:", key="msg_input", height=120)
submit = st.button("Submit")

if submit and msg.strip():
    
    st.session_state.chat_state["messages"].append(HumanMessage(content=msg.strip()))
    
    try:
        result = compiled_graph.invoke(st.session_state.chat_state)
        
        st.session_state.chat_state = result
        bot_response = result["messages"][-1].content
        st.subheader("Chatbot Response")
        st.write(bot_response)
    except Exception as e:
        st.error(f"Error during graph invocation: {e}")


if st.session_state.chat_state.get("messages"):
    st.subheader("Chat History")
    for m in st.session_state.chat_state["messages"]:
        
        c = getattr(m, "content", str(m))
        if isinstance(m, HumanMessage):
            st.markdown(f"**You:** {c}")
        else:
            st.markdown(f"**Bot:** {c}")
