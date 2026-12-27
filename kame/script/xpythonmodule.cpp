/***************************************************************************
        Copyright (C) 2002-2025 Kentaro Kitagawa
                           kitag@issp.u-tokyo.ac.jp

        This program is free software; you can redistribute it and/or
        modify it under the terms of the GNU General Public
        License as published by the Free Software Foundation; either
        version 2 of the License, or (at your option) any later version.

        You should have received a copy of the GNU General
        Public License and a list of authors along with this program;
        see the files COPYING and AUTHORS.
 ***************************************************************************/
//---------------------------------------------------------------------------
#include "xpythonmodule.h"
#include "xpythonsupport.h"

#include <pybind11/iostream.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/chrono.h>

#include "xlistnode.h"
#include "xitemnode.h"
#include "measure.h"

#include "driver.h"
#include "analyzer.h"
#include "primarydriver.h"
#include "primarydriverwiththread.h"
#include "secondarydriver.h"
#include "pythondriver.h"
#include "xnodeconnector.h"
#include "graph.h"
#include "xwavengraph.h"
#include "ui_graphnurlform.h"
#include "graphmathtool.h"
#include <QBuffer>
#include <QWidget>
#include <QAbstractButton>
#include <QLineEdit>
#include <QTextEdit>
#include <QSlider>
#include <QLabel>
#include <QSpinBox>
#include <QPushButton>
#include <QIcon>
#include <QToolButton>
#include <QTableWidget>
#include <QComboBox>
#include <QListWidget>
#include <QLCDNumber>

PYBIND11_DECLARE_HOLDER_TYPE(T, local_shared_ptr<T>, true)

namespace py = pybind11;

//Leaked on purpose, and never destroyed.  As a static OBJECT its destructor
//ran during __cxa_finalize_ranges at exit(), and it holds two things that must
//not be touched then: a pybind11::module_, whose release DECREFs a Python
//object after the interpreter is no longer in a state to dealloc one, and maps
//of std::function whose lambdas live in driver-module dylibs that may already
//be unloaded.  Observed as KAME "hanging" on quit: the DECREF segfaulted
//inside _Py_Dealloc, libruby's SIGSEGV handler (installed because KAME embeds
//Ruby too) caught it, and the process spun there at 100% instead of dying --
//identical stack across samples seconds apart.  The OS reclaims this at exit;
//nothing else needs it torn down.
//Still defined here, before PYBIND11_EMBEDDED_MODULE, for initialisation order.
KAMEPyBind &XPython::bind = *new KAMEPyBind();

PYBIND11_EMBEDDED_MODULE(kame, m
#ifdef PYBIND11_HAS_SUBINTERPRETER_SUPPORT //for free-threading python.
        , py::mod_gil_not_used()
#endif
        ) {
    XPython::bind.s_kame_module = m;

    //Binding XNode, Snapshot, Transaction, X***ValueNode, XTime, ...
    KAMEPyBind::export_embedded_module_basic(m);

    //XWaveNGraph
    KAMEPyBind::export_embedded_module_graph(m);

    KAMEPyBind::export_embedded_module_basic_drivers(m);

    KAMEPyBind::export_embedded_module_interface(m);

    KAMEPyBind::export_embedded_module_xqcon(m);
}

py::object KAMEPyBind::cast_to_pyobject(XNode::Payload *y) {
    local_shared_ptr<MapPayloadDownCasters> casters = m_payloadDownCasters;
    auto it = casters->find(std::type_index(typeid(*y)));
    if(it != casters->end()) {
        return (it->second.second)(y);
    }
    //manages to use its downmost base class.
    std::map<size_t, decltype(casters->begin()->second.second)> cand;
    for(auto &c: *casters) {
        //Cached results (serial >= SerialBaseForCache) serve the exact-match
        //find() above only.  They must not vote here: the election below picks
        //the LARGEST serial as "most derived", relying on declaration order
        //(base declared before derived), and cache serials sit above every
        //declaration.  Worst is the trivial cache a hopeless type leaves
        //behind (plain py::cast, succeeds for anything): one such entry made
        //every later fallback resolve to bare XNode/Payload for the rest of
        //the session (2026-07-30, RelaxFunc).
        if(c.second.first >= SerialBaseForCache)
            continue;
        try {
            auto x = (c.second.second)(y);
            if(x.cast<XNode::Payload*>()) {
                cand.emplace(c.second.first, c.second.second);
            }
        } catch (py::cast_error&) {
            continue;
        }
    }
    if(cand.size()) {
//        //caches the best result.
        //for free-threading python, this is attempted only once by CAS.
        auto newv = make_local_shared<MapPayloadDownCasters>( *casters);
        newv->emplace(std::type_index(typeid(*y)),
            std::make_pair(SerialBaseForCache + newv->size(), cand.rbegin()->second));
        m_payloadDownCasters.compareAndSwap(casters, newv);

        return cand.rbegin()->second(y); //the oldest choice, a declaration of the binding class must follow one for its base class.
    }
    return py::cast(y); //end up with XNode::Payload*
}
py::object KAMEPyBind::cast_to_pyobject(shared_ptr<XNode> y) {
    if( !y) return py::none();
    auto &yref = *y.get(); //to suppress a warning for typeid( *y).

    local_shared_ptr<MapNodeDownCasters> casters = m_xnodeDownCasters;

    auto it = casters->find(std::type_index(typeid(yref)));
    if(it != casters->end()) {
        return (it->second.second)(y);
    }
    //manages to use its downmost base class.
    std::map<size_t, decltype(casters->begin()->second.second)> cand;
    for(auto &c: *casters) {
        //Same rule as the Payload overload above: cached results are for the
        //exact-match find() only and carry no declaration order — letting them
        //vote hands the election to a trivial cache entry and everything
        //resolves to bare XNode.
        if(c.second.first >= SerialBaseForCache)
            continue;
        auto x = (c.second.second)(y);
        if(x.cast<shared_ptr<XNode>>())
            cand.emplace(c.second.first, c.second.second);
    }

    auto newv = make_local_shared<MapNodeDownCasters>( *casters);
    if(cand.size()) {
        //caches the best result.
        //for free-threading python, this is attempted only once by CAS.
        newv->emplace(std::type_index(typeid(yref)),
            std::make_pair(SerialBaseForCache + newv->size(), cand.rbegin()->second));
        m_xnodeDownCasters.compareAndSwap(casters, newv);

        return cand.rbegin()->second(y); //the oldest choice, a declaration of the binding class must follow one for its base class.
    }
    //caches trivial case.
    newv->emplace(std::type_index(typeid(yref)),
        std::make_pair(SerialBaseForCache + newv->size(), [](shared_ptr<XNode> x){return py::cast(x);}));
    m_xnodeDownCasters.compareAndSwap(casters, newv);
    //end up with XNode.
    return py::cast(y);
};

//For XQ**Connector, with customized deleter.
PYBIND11_DECLARE_HOLDER_TYPE(T, qshared_ptr<T>, true)

template <class QN, class N, class QW, typename...Args>
auto
export_xqcon() {
    auto &m = XPython::bind.kame_module();
    XString name = typeid(QN).name();
    int i = name.find('X');
    name = name.substr(i);

    //pybind11 does not allow to wrap the same class.
    //one holder class for one connector class.
    struct XQConnectorHolder_TMP : public XQConnectorHolder_ {
        XQConnectorHolder_TMP(XQConnector *con) : XQConnectorHolder_(con) {}
        ~XQConnectorHolder_TMP() {}
    };

    auto pyc = py::class_<XQConnectorHolder_TMP, XQConnectorHolder_, qshared_ptr<XQConnectorHolder_TMP>>(m, name.c_str());
    pyc.def(py::init([](const shared_ptr<N> &node, py::object widget, Args&&...args){
        if( !isMainThread())
            throw std::runtime_error("Be called from main thread.");
        if(auto x = dynamic_cast<QW*>(py::cast<QWidget*>(widget)))
            return
                qshared_ptr<XQConnectorHolder_TMP>(new XQConnectorHolder_TMP(
                    new QN(node, x, std::forward<Args>(args)...)));
        else
            throw std::runtime_error("Type mismatch.");
        })); //, py::keep_alive<0, 1>()
    return std::move(pyc);
}

//! A payload handed to Python, tied to a copy of the Snapshot it came from.
//! The wrapper cast_to_pyobject() makes is a bare pointer, valid while some
//! packet holds the payload, and nothing tied it to its Snapshot:
//! reference_internal does nothing for a py::object return.  Kept past its
//! Snapshot, a payload then read freed memory once the node committed again
//! (heap-use-after-free; `p = Snapshot(n)[n]`, or a one-liner losing the race).
//! Keeping it is the script's business, but it must not cost the process; it
//! now reads as of the Snapshot it came from.
//! A copy, never the Transaction itself: a live uncommitted Transaction makes
//! newer ones wait for it, up to the HANG watchdog.  A Snapshot holds no tags
//! (its constructor drops them, ~Snapshot has none to drop), so a copy of a
//! Transaction's view is inert -- and keeps that retry's copies alive too.
//! Only for a wrapper made just now: pybind11 hands out the one it already has
//! for the same payload, which its first copy keeps, and tying each Snapshot
//! to it again piled them up for as long as it was held (a polling loop).
static py::object
tiedToSnapshot(py::object payload, const Snapshot &source) {
    if(payload.ref_count() == 1) //created by this cast
        py::detail::keep_alive_impl(payload, py::cast(Snapshot(source)));
    return payload;
}

void
KAMEPyBind::export_embedded_module_basic(pybind11::module_& m) {
    auto bound_xnode = py::class_<XNode, shared_ptr<XNode>>(m, "XNode")
        .def("__repr__", [](shared_ptr<XNode> &self)->std::string{
            return formatString("<node[%s]\"%s\"@%p>", ("X" + self->getTypename()).c_str(), self->getName().c_str(), &*self);
        })
        .def("insert", [](shared_ptr<XNode> &self, shared_ptr<XNode> &child){
            if( !child)
                throw py::type_error("XNode.insert(): child must not be None.");
            self->insert(child); //commits, unlike insert(tr, child) below.
        }, py::call_guard<py::gil_scoped_release>())
        .def("insert", [](shared_ptr<XNode> &self, Transaction &tr, shared_ptr<XNode> &child){
            if( !child)
                throw py::type_error("XNode.insert(): child must not be None.");
            self->insert(tr, child); //its check for cycles may take a Snapshot of the child.
        }, py::call_guard<py::gil_scoped_release>())
        .def("release", [](shared_ptr<XNode> &self, shared_ptr<XNode> &child){
            if( !child)
                throw py::type_error("XNode.release(): child must not be None. "
                    "If you indexed a missing child (`node[\"Foo\"]` returned None), "
                    "guard with `if child is not None` before release().");
            self->release(child);
        }, py::call_guard<py::gil_scoped_release>())
        //Everything entering STM (Snapshot/trans/commit, incl. inside getChild/
        //release/disable/setUIEnabled) must run without the GIL: negotiation can
        //sleep behind a Python driver's Tx that is itself waiting for the GIL
        //(see CLAUDE.md driver-authoring rule #4).
        .def("__len__", [](shared_ptr<XNode> &self){return Snapshot( *self).size();}, py::call_guard<py::gil_scoped_release>())
        .def("__eq__", [](shared_ptr<XNode> &self, shared_ptr<XNode> &other){return self == other;}) //for self == other
        .def("__ne__", [](shared_ptr<XNode> &self, shared_ptr<XNode> &other){return self != other;}) //for self != other
        .def("getLabel", [](shared_ptr<XNode> &self)->std::string{return self->getLabel();})
        .def("getName", [](shared_ptr<XNode> &self)->std::string{return self->getName();})
        .def("getTypename", [](shared_ptr<XNode> &self)->std::string{return self->getTypename();})
        .def("isRuntime", [](shared_ptr<XNode> &self)->bool{return Snapshot( *self)[ *self].isRuntime();}, py::call_guard<py::gil_scoped_release>())
        .def("isDisabled", [](shared_ptr<XNode> &self)->bool{return Snapshot( *self)[ *self].isDisabled();}, py::call_guard<py::gil_scoped_release>())
        .def("disable", [](shared_ptr<XNode> &self) {self->disable();}, py::call_guard<py::gil_scoped_release>())
        .def("setUIEnabled", [](shared_ptr<XNode> &self, bool v) {self->setUIEnabled(v);}, py::call_guard<py::gil_scoped_release>())
        .def("isUIEnabled", [](shared_ptr<XNode> &self)->bool{return Snapshot( *self)[ *self].isUIEnabled();}, py::call_guard<py::gil_scoped_release>());
    py::class_<XNode::Payload>(m, "Node::Payload")
        .def("disable", [](XNode::Payload &self) {self.disable();})
        .def("setUIEnabled", [](XNode::Payload &self, bool v) {self.setUIEnabled(v);})
        .def("isRuntime", [](XNode::Payload &self)->bool{return self.isRuntime();})
        .def("isDisabled", [](XNode::Payload &self)->bool{return self.isDisabled();})
        .def("isUIEnabled", [](XNode::Payload &self)->bool{return self.isUIEnabled();});
    py::class_<Snapshot>(m, "Snapshot")
        //Snapshot construction can trigger bundling, which enters STM negotiation.
        //The GIL must be released while negotiating: XPythonDriver::analyzeRaw and
        //Python math-tool functors acquire the GIL from inside an in-flight
        //transaction, so holding the GIL here while parked in negotiation
        //deadlocks the whole STM (HANG watchdog abort).
        .def(py::init([](const shared_ptr<XNode> &x){
            if( !x)
                throw std::runtime_error("Error: not a node.");
            return Snapshot(*x);}
        ), py::keep_alive<1, 2>(), py::call_guard<py::gil_scoped_release>())
        .def("__repr__", [](Snapshot &self)->std::string{
            return formatString("<Snapshot@%p>", &self);
        })
        .def("size", [](Snapshot &self, const shared_ptr<XNode>&node){
            //size(node) and list(node) are noexcept, and their lookup throws for a
            //node outside the snapshot: std::terminate.  shot.list(Root()) on
            //Snapshot(Root()["Drivers"]) aborted KAME.  at() raises instead
            //(KAMENodeNotFoundError, as shot[node] does for a node outside it).
            if( !node)
                throw std::runtime_error("Error: not a node.");
            self.at( *node);
            return self.size(node);
        })
        .def("list", [](Snapshot &self)->std::vector<shared_ptr<XNode>>{
            std::vector<shared_ptr<XNode>> v;
            if(self.size())
                v.insert(v.begin(), self.list()->begin(), self.list()->end());
            return v;
        })
        .def("list", [](Snapshot &self, shared_ptr<XNode>&node){
            if( !node)
                throw std::runtime_error("Error: not a node.");
            self.at( *node); //as in size(node): raises, where size(node)/list(node) would terminate
            std::vector<shared_ptr<XNode>> v;
            if(self.size(node))
                v.insert(v.begin(), self.list(node)->begin(), self.list(node)->end());
            return v;
        })
        .def("__len__", [](Snapshot &self){return self.size();})
        .def("__getitem__", [](Snapshot &self, unsigned int pos)->shared_ptr<XNode>{
            if(self.size()) return self.list()->at(pos);
            throw pybind11::index_error("no child");            }
        )
        .def("__getitem__", [](Snapshot &self, shared_ptr<XNode> &node)->py::object{
            if( !node)
                throw std::runtime_error("Error: not a node.");
            return tiedToSnapshot(XPython::bind.cast_to_pyobject( &self.at( *node)), self);
        })
        .def("isUpperOf", &Snapshot::isUpperOf);
    py::class_<Transaction, Snapshot>(m, "Transaction")
        //Construction and commit/commitOrNext enter STM negotiation — release the
        //GIL for the same reason as the Snapshot constructor above (the
        //iterate_commit bindings below already do this).
        .def(py::init([](const shared_ptr<XNode> &x){
            if( !x)
                throw std::runtime_error("Error: not a node.");
            return Transaction(*x);
        }), py::keep_alive<1, 2>(), py::call_guard<py::gil_scoped_release>())
        .def("__iter__", [](Transaction &self)->Transaction &{ return self; })
        .def("__next__", [](Transaction &self)->Transaction &{
            // No starvation check needed here: commitOrNext() below calls
            // ++(*this) when the commit fails, and Transaction::operator++ is
            // where the bound lives.  See Node::throw_if_starved_.
            if(self.isModified() && self.commitOrNext())
                throw pybind11::stop_iteration();
            else
                return self;
        }, py::call_guard<py::gil_scoped_release>())
        .def("__repr__", [](Transaction &self)->std::string{
            return formatString("<Transaction@%p>", &self);
        })
        .def("commit", [](Transaction &self) {
            return self.commit();
        }, py::call_guard<py::gil_scoped_release>())
        .def("commitOrNext", [](Transaction &self) {
            return self.commitOrNext();
        }, py::call_guard<py::gil_scoped_release>())
        .def("__getitem__", [](Transaction &self, shared_ptr<XNode> &node)->py::object{
            if( !node)
                throw std::runtime_error("Error: not a node.");
            //Transaction has no at().  Tied to a Snapshot copy, not to self.
            return tiedToSnapshot(XPython::bind.cast_to_pyobject( &self[ *node]), self);
        })
        .def("__setitem__", [](Transaction &self, const shared_ptr<XNode> &y, int v){
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y)) {
                if(auto x = dynamic_pointer_cast<XIntNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XUIntNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XLongNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XULongNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XHexNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XBoolNode>(y))
                    self[ *x] = v; //deprecated
                else if(auto x = dynamic_pointer_cast<XDoubleNode>(y))
                    self[ *x] = v;
                else if(auto x = dynamic_pointer_cast<XComboNode>(y))
                    self[ *x] = v;
                else throw std::runtime_error("Error: type mismatch.");
            }
            else
                throw std::runtime_error("Error: not a value node.");
        })
        .def("__setitem__", [](Transaction &self, const shared_ptr<XNode> &y, bool v){
            if(auto x = dynamic_pointer_cast<XBoolNode>(y))
                self[ *x] = v; //deprecated
            else
                throw std::runtime_error("Error: not a value node.");
        })
        .def("__setitem__", [](Transaction &self, const shared_ptr<XNode> &y, const std::string &v){
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y))
                self[ *x].str(v);
            else
                throw std::runtime_error("Error: not a value node.");
        })
        .def("__setitem__", [](Transaction &self, const shared_ptr<XNode> &y, double v){
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y)) {
                if(auto x = dynamic_pointer_cast<XDoubleNode>(y))
                    self[ *x] = v;
                else
                    throw std::runtime_error("Error: type mismatch.");
            }
            else
                throw std::runtime_error("Error: not a value node.");
        });

    //XValueNodeBase and cousins.
    {   auto [node, payload] = XPython::bind.export_xnode<XValueNodeBase, XNode>();
        (*node)
        .def("__str__", [](shared_ptr<XValueNodeBase> &self)->std::string{return Snapshot( *self)[*self].to_str();}, py::call_guard<py::gil_scoped_release>())
        .def("set", [](shared_ptr<XValueNodeBase> &self, const std::string &s){trans(*self).str(s);}, py::call_guard<py::gil_scoped_release>())
        .def("load", [](shared_ptr<XValueNodeBase> &self, const std::string &s){
            // Priority-boosted set for .kam loading — same as XRuby::rvaluenode_load.
            // Scoped, not a hand-rolled pair: the pair always fell back to
            // UI_DEFERRABLE, so one load() from an MCP thread left SCRIPTING
            // for good.  ScopedPriority leaves a SCRIPTING thread alone and
            // otherwise restores whatever level the caller had.
            Transactional::ScopedPriority boost(Transactional::Priority::NORMAL);
            try { trans(*self).str(s); } catch(...) {}
        }, py::call_guard<py::gil_scoped_release>());
        //The value as text, for every value payload -- the only reading a combo
        //or item payload has. An item's text is getLabel() of the node it points
        //to, which may take a Snapshot: hence the GIL release.
        (*payload)
        .def("to_str", [](XValueNodeBase::Payload &self)->std::string{return self.to_str();}, py::call_guard<py::gil_scoped_release>())
        .def("__str__", [](XValueNodeBase::Payload &self)->std::string{return self.to_str();}, py::call_guard<py::gil_scoped_release>());}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XIntNode, int, XValueNodeBase>("XIntNode");
        (*payload)
        .def("__int__", [](XIntNode::Payload &self)->int{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XUIntNode, unsigned int, XValueNodeBase>("XUIntNode");
        (*payload)
        .def("__int__", [](XUIntNode::Payload &self)->unsigned int{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XLongNode, long, XValueNodeBase>("XLongNode");
        (*payload)
        .def("__int__", [](XLongNode::Payload &self)->long{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XULongNode, unsigned long, XValueNodeBase>("XULongNode");
        (*payload)
        .def("__int__", [](XULongNode::Payload &self)->unsigned long{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XHexNode, unsigned long, XValueNodeBase>("XHexNode");
        (*payload)
        //!< `unsigned long`, not `unsigned int` — the node's value type (see XHexNode's str_).
        .def("__int__", [](XHexNode::Payload &self)->unsigned long{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XBoolNode, bool, XValueNodeBase>("XBoolNode");
        (*payload)
        .def("__bool__", [](XBoolNode::Payload &self)->bool{return self;});}
    {   auto [node, payload] = XPython::bind.export_xvaluenode<XDoubleNode, double, XValueNodeBase>("XDoubleNode");
        (*payload)
        .def("__float__", [](XDoubleNode::Payload &self)->double{return self;});}
    XPython::bind.export_xvaluenode<XStringNode, std::string, XValueNodeBase>("XStringNode");
    {   auto [node, payload] = XPython::bind.export_xnode<XItemNodeBase, XValueNodeBase>();
        //Labels: what set() matches against, and what the combo box lists.
        auto labels = [](const std::vector<XItemNodeBase::Item> &items) {
            std::vector<std::string> v;
            for(auto &&x: items)
                v.push_back(x.label);
            return v;
        };
        (*node)
        //Both snapshot (the list, and getLabel() of every item), so the GIL is released.
        .def("itemStrings", [labels](shared_ptr<XItemNodeBase> &self) {
            auto list = self->listOfItems();
            return labels(self->itemStrings(Snapshot(list ? *list : *self)));
        }, py::call_guard<py::gil_scoped_release>())
        .def("itemStrings", [labels](shared_ptr<XItemNodeBase> &self, const Snapshot &shot) {
            //itemStrings() looks the list up through noexcept accessors, where a
            //list outside \a shot is std::terminate. at() raises instead
            //(KAMENodeNotFoundError, as shot[node] does for a node outside it).
            if(auto list = self->listOfItems())
                shot.at( *list);
            return labels(self->itemStrings(shot));
        }, py::call_guard<py::gil_scoped_release>())
        .def("autoSetAny", &XItemNodeBase::autoSetAny);}
    {   auto [node, payload] = XPython::bind.export_xnode<XComboNode, XItemNodeBase, bool>("XComboNode");
        (*node)
        .def("add", [](shared_ptr<XComboNode> &self, const std::string &s){trans(*self).add(s);}, py::call_guard<py::gil_scoped_release>())
        .def("add", [](shared_ptr<XComboNode> &self, const std::vector<std::string> &strlist){
            self->iterate_commit([=](Transaction &tr){
                for(auto &s: strlist)
                    tr[ *self].add(s);
            });
        }, py::call_guard<py::gil_scoped_release>())
        .def("set", [](shared_ptr<XComboNode> &self, const std::string &s){trans(*self) = s;}, py::call_guard<py::gil_scoped_release>())
        .def("set", [](shared_ptr<XComboNode> &self, int x){trans(*self) = x;}, py::call_guard<py::gil_scoped_release>());}

    {   auto [node, payload] = XPython::bind.export_xnode<XListNodeBase, XNode>();
        (*node)
        .def("typenames", [](shared_ptr<XListNodeBase> &self) -> std::vector<std::string> {
            // Registered type keys for createByTypename(). Empty list
            // for plain XListNode<T> (those accept only the fixed T).
            std::vector<std::string> ret;
            for(auto &n: self->typenames()) ret.push_back(n);
            return ret;
        })
        .def("typelabels", [](shared_ptr<XListNodeBase> &self) -> std::vector<std::string> {
            std::vector<std::string> ret;
            for(auto &n: self->typelabels()) ret.push_back(n);
            return ret;
        })
        .def("createByTypename", [](shared_ptr<XListNodeBase> &self, const std::string &type, const std::string &name) -> shared_ptr<XNode> {
            // Driver/Node construction may build Qt widgets (a QForm), which must run on
            // the GUI main thread; otherwise qshared_ptr(Y*) trips assert(isMainThread())
            // and the process aborts (SIGABRT). Lists reporting
            // !isThreadSafeDuringCreationByTypename() are dispatched to the main thread
            // via kame_mainthread(), mirroring the .kam loader's _KamNode.create() in
            // xpythonsupport.py — so every python caller (interactive cells, MCP
            // execute_code, asyncio tasks) is protected, not just the .kam path.
            //
            // Either way createByTypename runs without the GIL: it commits, and
            // the list's listeners start transactions of their own within that
            // commit (XChartList makes a chart for each new scalar entry). With
            // the GIL held, a driver thread taking it inside its transaction --
            // a Python math tool's functor, or that functor's destructor when a
            // bundle drops an old payload -- waits on us while we negotiate
            // against it, until the HANG watchdog aborts (2026-11-02, on the
            // main thread via kame_mainthread). Python-defined types take the
            // GIL back in their creators.
            if(self->isThreadSafeDuringCreationByTypename() || isMainThread()) {
                py::gil_scoped_release rel;
                return self->createByTypename(type, name);
            }
            py::object child = XPython::bind.kame_module().attr("kame_mainthread")(
                py::cpp_function([self, type, name]() -> shared_ptr<XNode> {
                    py::gil_scoped_release rel;
                    return self->createByTypename(type, name);
                }));
            if(child.is_none())
                return nullptr;
            return child.cast<shared_ptr<XNode>>();
        })
        .def("isThreadSafeDuringCreationByTypename",
             [](shared_ptr<XListNodeBase> &self){ return self->isThreadSafeDuringCreationByTypename(); });}
    {   auto [node, payload] = XPython::bind.export_xnode<XTouchableNode, XNode>();
        (*node)
        .def("touch", [](shared_ptr<XTouchableNode> &self){trans(*self).touch();}, py::call_guard<py::gil_scoped_release>());}

    bound_xnode.def("__getitem__", [](shared_ptr<XNode> &self, unsigned int pos)->py::object {
            //Snapshot construction negotiates (release the GIL for it), but
            //cast_to_pyobject needs the GIL — hence no call_guard here.
            auto shot = [&]{ py::gil_scoped_release rel; return Snapshot( *self); }();
            if( !shot.size())
                throw pybind11::index_error("no child");
            return XPython::bind.cast_to_pyobject(shot.list()->at(pos));
        })
        .def("dynamic_cast", [](shared_ptr<XNode> &self)->py::object {return XPython::bind.cast_to_pyobject(self);})
        .def("__getitem__", [](shared_ptr<XNode> &self, const std::string &str)->py::object{
            //getChild takes a Snapshot internally; same split as above.
            auto y = [&]{ py::gil_scoped_release rel; return self->getChild(str); }();
            return XPython::bind.cast_to_pyobject(y);
        })
        .def("__setitem__", [](shared_ptr<XNode> &self, const std::string &str, int v){
            auto y = self->getChild(str);
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y)) {
                if(auto x = dynamic_pointer_cast<XIntNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XUIntNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XLongNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XULongNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XHexNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XBoolNode>(y))
                    trans( *x) = v; //deprecated feature.
                else if(auto x = dynamic_pointer_cast<XDoubleNode>(y))
                    trans( *x) = v;
                else if(auto x = dynamic_pointer_cast<XComboNode>(y))
                    trans( *x) = v;
                else throw std::runtime_error("Error: type mismatch.");
            }
            else
                throw std::runtime_error("Error: not a value node.");
        }, py::call_guard<py::gil_scoped_release>())
        .def("__setitem__", [](shared_ptr<XNode> &self, const std::string &str, bool v){
            auto y = self->getChild(str);
            if(auto x = dynamic_pointer_cast<XBoolNode>(y))
                trans( *x) = v;
            else throw std::runtime_error("Error: type mismatch.");
        }, py::call_guard<py::gil_scoped_release>())
        .def("__setitem__", [](shared_ptr<XNode> &self, const std::string &str, const std::string &v){
            auto y = self->getChild(str);
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y))
                trans( *x).str(v);
            else
                throw std::runtime_error("Error: not a value node.");
        }, py::call_guard<py::gil_scoped_release>())
        .def("__setitem__", [](shared_ptr<XNode> &self, const std::string &str, double v){
            auto y = self->getChild(str);
            if(auto x = dynamic_pointer_cast<XValueNodeBase>(y)) {
                if(auto x = dynamic_pointer_cast<XDoubleNode>(y))
                    trans( *x) = v;
                else
                    throw std::runtime_error("Error: type mismatch.");
            }
            else
                throw std::runtime_error("Error: not a value node.");
        }, py::call_guard<py::gil_scoped_release>())
        //! Closure-style transaction.  The Python callable is invoked
        //! with the Transaction; the closure may be re-invoked any
        //! number of times on CAS conflict, so keep it idempotent.
        //!
        //! SIGINT / KeyboardInterrupt: the C++ STM retry loop runs
        //! with the GIL **released**, so the Python signal handler
        //! thread can run concurrently.  After each closure invocation
        //! we call `PyErr_CheckSignals()` — if a pending signal (e.g.
        //! SIGINT from Ctrl+C) has set an error, we throw
        //! `py::error_already_set` so the Python `KeyboardInterrupt`
        //! propagates out of `iterate_commit` instead of letting the
        //! retry loop spin forever.  This is critical for MCP/AI
        //! control where a livelocking closure must be interruptible.
        .def("iterate_commit", [](shared_ptr<XNode> &self, py::object pyfunc)->Snapshot {
            py::gil_scoped_release release_gil;
            return self->iterate_commit([&](Transaction &tr){
                py::gil_scoped_acquire acquire_gil;
                pyfunc(tr);
                if(PyErr_CheckSignals() != 0)
                    throw py::error_already_set();
            });
        })
        //! Closure-style transaction with conditional commit.  The
        //! Python callable is invoked with the Transaction and must
        //! return a bool: True commits, False retries from the start
        //! (no commit attempt).  Use when an intermediate operation
        //! like `parent.insert(tr, child, True)` may fail because the
        //! tree shape changed under us, and we want to retry from
        //! scratch.  Like `iterate_commit`, the closure may be
        //! re-invoked any number of times on CAS conflict — keep it
        //! idempotent.  SIGINT-responsive (see `iterate_commit`).
        .def("iterate_commit_if", [](shared_ptr<XNode> &self, py::object pyfunc)->Snapshot {
            py::gil_scoped_release release_gil;
            return self->iterate_commit_if([&](Transaction &tr)->bool {
                py::gil_scoped_acquire acquire_gil;
                py::object ret = pyfunc(tr);
                if(PyErr_CheckSignals() != 0)
                    throw py::error_already_set();
                return py::cast<bool>(ret);
            });
        })
        //! Closure-style transaction with bounded retry.  The Python
        //! callable returns True to keep retrying (continue the
        //! commit attempt loop), or False to give up — in which case
        //! no commit happens and control returns.  Use when the
        //! caller needs to cap retry count or has an external abort
        //! condition.  Returns void (no Snapshot — the loop may have
        //! given up before committing).  SIGINT-responsive (see
        //! `iterate_commit`).
        .def("iterate_commit_while", [](shared_ptr<XNode> &self, py::object pyfunc) {
            py::gil_scoped_release release_gil;
            self->iterate_commit_while([&](Transaction &tr)->bool {
                py::gil_scoped_acquire acquire_gil;
                py::object ret = pyfunc(tr);
                if(PyErr_CheckSignals() != 0)
                    throw py::error_already_set();
                return py::cast<bool>(ret);
            });
        });

    {   auto [node, payload] = XPython::bind.export_xnode<XScriptingThread, XNode, const std::string &>();
        (*node)
            .def("setLabel", [](shared_ptr<XScriptingThread> &node, const std::string &l){node->setLabel(l);})
            .def("isRunning", &XScriptingThread::isRunning)
            .def("isAlive", &XScriptingThread::isAlive)
            .def("kill", &XScriptingThread::kill)
            .def("resume", &XScriptingThread::resume);
    }

    py::class_<XTime>(m, "XTime")
        .def(py::init([](const system_clock::time_point &t)->XTime{return {t};}));
    py::implicitly_convertible<system_clock::time_point, XTime>();
//    py::implicitly_convertible<XTime, system_clock::time_point>();

    //! Per-thread transaction priority for the STM negotiator.  Use
    //! `SCRIPTING` for external scripting callers (MCP, ZMQ, AI-driven
    //! inspection): like the other low-set levels, privilege it claims
    //! is revocable and a starved Tx ends in the starvation exit rather
    //! than retrying forever (Transactional::Priority says what each
    //! level does in the default build, which is not the "yields for
    //! ~1 s, then escalates" this comment used to promise).
    py::enum_<Transactional::Priority>(m, "Priority")
        .value("NORMAL",        Transactional::Priority::NORMAL)
        .value("LOWEST",        Transactional::Priority::LOWEST)
        .value("UI_DEFERRABLE", Transactional::Priority::UI_DEFERRABLE)
        //! HIGHEST is deliberately NOT exposed.  It is not a priority: the
        //! negotiator's only special case for it is
        //! `if(entry_pr == Priority::HIGHEST) break;` at the top of the round
        //! loop, so the thread stops waiting for anyone — but nothing makes
        //! anyone wait for IT.  Deference comes solely from a Reserved
        //! (privilege) stamp, which `fair_mode_blocks_me` checks and which is
        //! granted priority-blind.  Measured: one HIGHEST thread among seven
        //! NORMAL claims privilege never (0.000/slow commit) and needs it
        //! never (5 slow commits in 4 s) because its peers are asleep; two
        //! HIGHEST threads collide and slow commits go 5 -> 1334, and four
        //! cost 10x throughput, eight 42x.  A name that reads as "go faster"
        //! for something that mainly makes everyone else slower does not
        //! belong in a scripting API.  A script that wants bounded latency
        //! wants `ScopedWaitBudget`, which says how long it is willing to wait
        //! instead of refusing to wait at all.
        .value("SCRIPTING",     Transactional::Priority::SCRIPTING)
        .export_values();
    //! `setCurrentPriorityMode` enforces a one-way trapdoor at
    //! `SCRIPTING`: once a thread enters SCRIPTING, any subsequent
    //! attempt to change the priority is rejected.  This is a
    //! safety guarantee for MCP/AI-driven sessions — the AI cannot
    //! elevate its own privilege to disrupt a live measurement
    //! loop, no matter what code it generates.  Initial entry into
    //! SCRIPTING (from any other level) is allowed; calls with
    //! `SCRIPTING` while already at SCRIPTING are silent no-ops.
    //!
    //! The level is per OS thread, so the trapdoor alone guards only the
    //! thread that set it; xpythonsupport.py wraps threading.Thread.start
    //! so that threads a SCRIPTING thread starts enter SCRIPTING too.
    //!
    //! Python sessions that never set SCRIPTING keep the kernel thread's
    //! default (UI_DEFERRABLE) and can switch freely.  Note a notebook is
    //! NOT one of them once an MCP client has connected: both execute on
    //! the one kernel thread, which the MCP server locks on connect.
    m.def("setCurrentPriorityMode", [](Transactional::Priority pr){
        // The enum value is not exported, but pybind11 will still construct a
        // Priority from an int, so reject it here too rather than rely on the
        // name being absent.
        if(pr == Transactional::Priority::HIGHEST)
            throw std::runtime_error(
                "Priority::HIGHEST is not available from scripts.  It does not "
                "prioritise the caller — it only stops the caller from waiting, "
                "while nothing makes its peers wait for it, and two such "
                "threads starve each other.  Use a wait budget "
                "(Transactional::ScopedWaitBudget on the C++ side) to bound "
                "latency instead.");
        auto cur = Transactional::getCurrentPriorityMode();
        if(cur == Transactional::Priority::SCRIPTING
           && pr != Transactional::Priority::SCRIPTING) {
            throw std::runtime_error(
                "Priority::SCRIPTING is sticky and cannot be changed "
                "to another level.  This thread is running under "
                "external-scripting mode (MCP / AI / ZMQ), which is "
                "locked to SCRIPTING to protect the measurement loop "
                "from privilege contention.");
        }
        Transactional::setCurrentPriorityMode(pr);
    },
          "Set this thread's Tx privilege priority.  SCRIPTING is\n"
          "a one-way trapdoor — once set, the priority cannot be\n"
          "changed (RuntimeError on attempt).  Use SCRIPTING for\n"
          "MCP/ZMQ/AI handlers; other levels can be switched freely.");
    m.def("getCurrentPriorityMode", &Transactional::getCurrentPriorityMode);

    //Exceptions
    py::register_exception<XNode::NodeNotFoundError>(m, "KAMENodeNotFoundError", PyExc_KeyError);
    py::register_exception<XKameError>(m, "KAMEError", PyExc_RuntimeError);
}

struct PyFunc1DMathTool {
    ~PyFunc1DMathTool() {
        if( !pyfunc) return;
        pybind11::gil_scoped_acquire guard;
        pyfunc.reset();
    }
    using cv_iterator = std::vector<XGraph::VFloat>::const_iterator;
    using ret_type = typename XGraph1DMathToolX<PyFunc1DMathTool, false>::ret_type;

    ret_type
    operator()(cv_iterator xbegin, cv_iterator xend, cv_iterator ybegin, cv_iterator yend){
        pybind11::gil_scoped_acquire guard;
        auto pf = pyfunc;
        if( !pf)
            return {};
        try {
            using namespace Eigen;
            auto xvec = Map<const VectorXd, 0>( &*xbegin, xend - xbegin);
            auto yvec = Map<const VectorXd, 0>( &*ybegin, yend - ybegin);
            return py::cast<ret_type>((*pf)(Ref<const VectorXd>(xvec), Ref<const VectorXd>(yvec)));
        }
        catch (pybind11::error_already_set& e) {
            gErrPrint(i18n("Python error: ") + e.what());
        }
        catch (std::runtime_error &e) {
            gErrPrint(i18n("Python KAME binding error: ") + e.what());
        }
        catch (...) {
            gErrPrint(i18n("Unknown python error."));
        }
        return {};
    }
    std::shared_ptr<py::object> pyfunc;
};

template <class PyFunc, class MathTool, class MathToolList>
class XPythonGraphMathTool : public MathTool {
public:
    using MathTool::MathTool;

    virtual bool releaseEntries(Transaction &tr) override {
        bool ret = MathTool::releaseEntries(tr);
        if(ret) {
            //clears an extra reference counting.
            pybind11::gil_scoped_acquire guard;
            m_self_creating = pybind11::none();
            //now python will free this.
        }
        return ret;
    }

    //! registers run-time driver class defined in python, into XGraph1DMathToolList.
    //! \sa XListNodeBase::createByTypename(), XNode::getTypename(), XTypeHolder<>.
    static void exportClass(const std::string &key, pybind11::object cls, const std::string &label) {
        MathToolList::s_types.eraseCreator(key); //erase previous info.
        MathToolList::s_types.insertCreator(key, [key, pcls = sharedPyObject(cls)](const char *name, bool runtime,
            std::reference_wrapper<Transaction> tr,
            const shared_ptr<XScalarEntryList> &entries, const shared_ptr<XDriver> &driver,
            const shared_ptr<XPlot> &plot, const shared_ptr<XNode> &parentList, const std::vector<std::string> &entrynames)->shared_ptr<XNode> {
            pybind11::gil_scoped_acquire guard;
            pybind11::object obj = ( *pcls)(name, runtime, ref(tr), entries, driver, plot, parentList, entrynames); //createOrphan in python side.
            auto pytool = dynamic_pointer_cast<XPythonGraphMathTool>
                (obj.cast<shared_ptr<XNode>>());
            if( !pytool)
                throw std::runtime_error("Tool creation failed.");
            pytool->m_self_creating = obj; //pybind11::cast(driver); //for persistence of python-side class.
            return pytool;
        }, label);
    }
private:
    pybind11::object m_self_creating; //to increase reference counter.
};

template class XPythonGraphMathTool<PyFunc1DMathTool, XGraph1DMathToolX<PyFunc1DMathTool, false>, XGraph1DMathToolList>;

using XPythonGraph1DMathTool = XPythonGraphMathTool<PyFunc1DMathTool, XGraph1DMathToolX<PyFunc1DMathTool, false>, XGraph1DMathToolList>;

struct PyFunc2DMathTool {
    ~PyFunc2DMathTool() {
        if( !pyfunc) return;
        pybind11::gil_scoped_acquire guard;
        pyfunc.reset();
    }

    using ret_type = typename XGraph2DMathToolX<PyFunc2DMathTool, false>::ret_type;

    ret_type
    operator()(const uint32_t *leftupper, unsigned int width,
                      unsigned int stride, unsigned int numlines, double coefficient, double offset,
                      const std::vector<uint8_t> &mask){
        using namespace Eigen;
        using RMatrixXu32 = Matrix<uint32_t, Dynamic, Dynamic, RowMajor>;
        using RMatrixXu8 = Matrix<uint8_t, Dynamic, Dynamic, RowMajor>;
        auto cmatrix = Map<const RMatrixXu32, 0, Stride<Dynamic, 1>>(
            leftupper, numlines, width, Stride<Dynamic, 1>(stride, 1));
        pybind11::gil_scoped_acquire guard;
        auto pf = pyfunc;
        if( !pf)
            return {};
        try {
            if(mask.empty()) {
                //no mask — pass ones matrix.
                RMatrixXu8 ones = RMatrixXu8::Ones(numlines, width);
                return py::cast<ret_type>((*pf)(Ref<const RMatrixXu32>(cmatrix),
                    width, stride, numlines, coefficient, offset, Ref<const RMatrixXu8>(ones)));
            }
            auto cmask = Map<const RMatrixXu8>(mask.data(), numlines, width);
            return py::cast<ret_type>((*pf)(Ref<const RMatrixXu32>(cmatrix),
                width, stride, numlines, coefficient, offset, Ref<const RMatrixXu8>(cmask)));
        }
        catch (pybind11::error_already_set& e) {
            gErrPrint(i18n("Python error: ") + e.what());
        }
        catch (std::runtime_error &e) {
            gErrPrint(i18n("Python KAME binding error: ") + e.what());
        }
        catch (...) {
            gErrPrint(i18n("Unknown python error."));
        }
        return {};
    }
    std::shared_ptr<py::object> pyfunc;
};

template class XPythonGraphMathTool<PyFunc2DMathTool, XGraph2DMathToolX<PyFunc2DMathTool, false>, XGraph2DMathToolList>;

using XPythonGraph2DMathTool = XPythonGraphMathTool<PyFunc2DMathTool, XGraph2DMathToolX<PyFunc2DMathTool, false>, XGraph2DMathToolList>;

template <class PyMathTool, class MathTool>
void export_mathtool(const char *name) {
    auto [node, payload] = XPython::bind.export_xnode<PyMathTool, MathTool,
            Transaction&, const shared_ptr<XScalarEntryList> &,
            const shared_ptr<XDriver> &, const shared_ptr<XPlot> &, const shared_ptr<XNode> &, const std::vector<std::string> &>(name);
    (*node)
        .def_static("exportClass", &PyMathTool::exportClass)
        .def("setFunctor", [](shared_ptr<PyMathTool> &self, py::object f){
            //Copy the py::object under the GIL, release it for the STM commit
            //(negotiation can sleep behind a Python driver's Tx waiting for the
            //GIL), and keep the OLD functor alive until the GIL is back — its
            //final decref must not happen GIL-less inside the commit.
            auto pf = std::make_shared<py::object>(std::move(f));
            shared_ptr<py::object> old;
            {
                py::gil_scoped_release rel;
                self->iterate_commit([&](Transaction &tr){
                    old = tr[ *self].functor.pyfunc;
                    tr[ *self].functor.pyfunc = pf;
                });
            }
        });
    (*payload)
        .def("setFunctor", [](typename PyMathTool::Payload &self, py::object f){
            self.functor.pyfunc = std::make_shared<py::object>(f);
        });
}

//! Whether \a self may write through Payload::tr(), the Transaction it was
//! copied in.  That pointer is valid only while the transaction is: a payload
//! a Snapshot hands out keeps the pointer of whichever transaction committed
//! it, long gone, and dereferencing it was a use-after-free.  Comparing \a self
//! with the committed payload by identity alone let any Snapshot older than
//! the last commit through.  Serials settle it without touching that pointer:
//! a transaction's copies take its serial, which is past everything it read,
//! so only a copy newer than the committed payload can be in a live one.
//! \return false for a live transaction's copy that a commit has landed behind.
//! Its own commit fails and its loop comes round again with a fresh copy, so it
//! is left alone -- as is any older payload, which no transaction owns.
//! \throw std::runtime_error for the committed payload itself.
static bool
isWritableThroughTr(XWaveNGraph::Payload &self, const char *func) {
    auto &node = static_cast<XWaveNGraph &>(self.node());
    bool is_committed;
    int64_t newer;
    {
        py::gil_scoped_release rel; //STM negotiation; see CLAUDE.md rule 4.
        Snapshot shot(node);
        const auto &committed = shot[node];
        is_committed = ( &committed == &self);
        newer = (int64_t)((uint64_t)self.serial() - (uint64_t)committed.serial());
    }
    if(is_committed)
        throw std::runtime_error(std::string(func) + "() needs a Transaction payload: "
            "use `for tr in Transaction(node): tr[node]." + func + "(...)`.");
    return newer > 0;
}

//! For the forms that name their transaction: `self` must be `tr`'s copy of
//! its node, so that self.tr() is `tr`, which the caller keeps alive.
//! 	hrow std::runtime_error otherwise.
static void
requireCopyOf(XWaveNGraph::Payload &self, Transaction &tr, const char *func) {
    auto &node = static_cast<XWaveNGraph &>(self.node());
    bool same;
    {
        py::gil_scoped_release rel; //tr[node] may copy the payload; see CLAUDE.md rule 4.
        same = ( &tr[node] == &self);
    }
    if( !same)
        throw std::runtime_error(std::string(func) + "(tr, ...) needs tr[node] itself: "
            "use `tr[node]." + func + "(tr, ...)` with the same `tr`.");
}

void
KAMEPyBind::export_embedded_module_graph(pybind11::module_& m) {
    {   auto [node, payload] = XPython::bind.export_xnode<XGraph, XNode>();
        (*node);
        (*payload);
    }
    XPython::bind.export_xnode<XAxis, XNode>();
    XPython::bind.export_xnode<XPlot, XNode>();
    XPython::bind.export_xnode<XXYPlot, XPlot>();
    {   auto [node, payload] = XPython::bind.export_xnode<X2DImagePlot, XPlot>();
    (*payload)
        .def("to_png", [](X2DImagePlot::Payload &self) -> py::bytes {
            auto img = self.image();
            if( !img) return py::bytes();
            // Strip color space from grayscale images to avoid libpng warning
            // ("RGB color space not permitted on grayscale PNG").
            QImage out = *img;
            if(out.isGrayscale() && out.colorSpace().isValid())
                out.setColorSpace(QColorSpace());
            QByteArray ba;
            QBuffer buf(&ba);
            // Cannot realistically fail on an in-memory buffer, but if it ever
            // did, save() would write nowhere and this would hand Python a
            // zero-byte PNG that looks like a valid result.
            if( !buf.open(QIODevice::WriteOnly))
                throw std::runtime_error("to_png: cannot open the PNG buffer");
            if( !out.save(&buf, "PNG"))
                throw std::runtime_error("to_png: PNG encoding failed");
            return py::bytes(ba.constData(), ba.size());
        })
        .def("imageWidth", [](X2DImagePlot::Payload &self) -> int {
            auto img = self.image();
            return img ? img->width() : 0;
        })
        .def("imageHeight", [](X2DImagePlot::Payload &self) -> int {
            auto img = self.image();
            return img ? img->height() : 0;
        });
    }
    XPython::bind.export_xnode<XGraphNToolBox, XNode>();
    {   auto [node, payload] = XPython::bind.export_xnode<XWaveNGraph, XGraphNToolBox,
                XQGraph *, QLineEdit *, QAbstractButton *, QPushButton *>();
    (*node)
        .def("drawGraph", &XWaveNGraph::drawGraph)
        .def("clearPlots", &XWaveNGraph::clearPlots);
    (*payload)
        .def("clearPoints", [](XWaveNGraph::Payload &self){
            if(isWritableThroughTr(self, "clearPoints"))
                self.clearPoints();
        })
        //With the transaction named, nothing is guessed: the payload must be
        //this transaction's copy of the node, and the transaction is alive
        //because the caller holds it.  The forms without `tr` cannot tell a
        //live transaction's copy from one an abandoned transaction left
        //behind, whose tr() points at the destroyed transaction.
        .def("clearPoints", [](XWaveNGraph::Payload &self, Transaction &tr){
            requireCopyOf(self, tr, "clearPoints");
            self.clearPoints();
        })
        //setColumn() requires a column as long as rowCount(), which nothing
        //on the Python side could set: a graph could not be filled from there.
        .def("setRowCount", [](XWaveNGraph::Payload &self, unsigned int rows){
            if(isWritableThroughTr(self, "setRowCount"))
                self.setRowCount(rows);
        })
        .def("setRowCount", [](XWaveNGraph::Payload &self, Transaction &tr, unsigned int rows){
            requireCopyOf(self, tr, "setRowCount");
            self.setRowCount(rows);
        })
        .def("insertPlot", [](XWaveNGraph::Payload &self,
             Transaction &tr, const std::string &label, int colx, int coly1, int coly2, int colw, int colz){
            return self.insertPlot(tr, label, colx, coly1, coly2, colw, colz);
        })
        //A list of labels.  It took std::initializer_list, which pybind11 has no
        //caster for, so every call from Python raised TypeError.
        //setCols(), setLabel() and setColumn() write only the payload, but a
        //committed payload (Snapshot(node)[node]) is shared with every live
        //Snapshot and with the drawing and dump threads, which index m_cols:
        //resizing it under them reads freed memory.  Same guard as clearPoints().
        .def("setCols", [](XWaveNGraph::Payload &self, const std::vector<std::string> &labels){
            if( !isWritableThroughTr(self, "setCols"))
                return;
            std::vector<const char *> cstrs;
            for(auto &&l: labels)
                cstrs.push_back(l.c_str());
            self.setColCount(labels.size(), cstrs.data());
        })
        .def("colCount", &XWaveNGraph::Payload::colCount)
        .def("rowCount", &XWaveNGraph::Payload::rowCount)
        .def("numPlots", &XWaveNGraph::Payload::numPlots)
        .def("setLabel", [](XWaveNGraph::Payload &self, unsigned int col, const std::string &label){
            if(isWritableThroughTr(self, "setLabel"))
                self.setLabel(col, label.c_str());
        })
        .def("labels", [](XWaveNGraph::Payload &self){
            std::vector<std::string> list;
            for(auto &x: self.labels())
                list.push_back(x);
            return list;
        })
        .def("setColumn", [](XWaveNGraph::Payload &self, unsigned int n, std::vector<double> &&data, unsigned int prec){
            if(isWritableThroughTr(self, "setColumn"))
                self.setColumn(n, std::move(data), prec);
        })
        .def("getColumn", [](XWaveNGraph::Payload &self, unsigned int n){
            std::vector<XGraph::VFloat> buf;
            auto &col = self.getColumn(n, buf);
            return std::vector<double>(col.begin(), col.end());
        });
    }

    XPython::bind.export_xnode<XGraphMathTool, XNode>();
    XPython::bind.export_xnode<XGraph1DMathTool, XGraphMathTool>();
    {   auto [node, payload] = XPython::bind.export_xnode<XGraph2DMathTool, XGraphMathTool>();
        (*node)
            .def("setArbitraryMask", &XGraph2DMathTool::setArbitraryMask);
        (*payload)
            .def("setMask", [](XGraph2DMathTool::Payload &self, const std::vector<uint8_t> &mask) {
                self.m_mask = std::make_shared<std::vector<uint8_t>>(mask); //deep copy.
            })
            .def("mask", [](const XGraph2DMathTool::Payload &self) -> std::vector<uint8_t> {
                return self.m_mask ? *self.m_mask : std::vector<uint8_t>();
            });
    }

    // Register C++ concrete 2D math tool types so dynamic_cast() resolves to XGraph2DMathTool.
    XPython::bind.export_xnode<XGraph2DMathToolSum, XGraph2DMathTool>();
    XPython::bind.export_xnode<XGraph2DMathToolAverage, XGraph2DMathTool>();

    export_mathtool<XPythonGraph1DMathTool, XGraph1DMathTool>("XPythonGraph1DMathTool");

    export_mathtool<XPythonGraph2DMathTool, XGraph2DMathTool>("XPythonGraph2DMathTool");

}

void
KAMEPyBind::export_embedded_module_basic_drivers(pybind11::module_& m) {
    //Driver classes
    {   auto [node, payload] = XPython::bind.export_xnode<XDriver, XNode>();
        (*node)
        .def("showForms", [](shared_ptr<XDriver> &driver){
            if( !isMainThread())
                throw std::runtime_error("Be called from main thread.");
            driver->showForms();});
        (*payload)
        .def("time", [](XDriver::Payload &self)->system_clock::time_point{return self.time();})
        .def("timeAwared", [](XDriver::Payload &self)->system_clock::time_point{return self.timeAwared();});}
    {   auto [node, payload] = XPython::bind.export_xnode<XScalarEntry, XNode,
            const shared_ptr<XDriver> &, const char *>();
        (*node)
            .def("driver", &XScalarEntry::driver)
            .def("value", [](shared_ptr<XScalarEntry> &self, Transaction &tr, double val){self->value(tr, val);})
            .def("storeValue", [](shared_ptr<XScalarEntry> &self, Transaction &tr){ self->storeValue(tr);});
        (*payload)
            .def("isTriggered", &XScalarEntry::Payload::isTriggered);
    }
    XPython::bind.export_xnode<XScalarEntryList, XListNodeBase>("XScalarEntryList"); //needed to be used as an argument.
    XPython::bind.export_xnode<XDriverList, XListNodeBase>("XDriverList"); //needed to be used as an argument.
    XPython::bind.export_xnode<XPointerItemNode<XDriverList>, XItemNodeBase>("XDriverPointerItemNode");
    //for Driver selection
    XPython::bind.export_xvaluenode<XItemNode<XDriverList, XDriver>,
            shared_ptr<XDriver>, XPointerItemNode<XDriverList>,
            Transaction &, shared_ptr<XDriverList> &, bool>("XDriverItemNode");
    XPython::bind.export_xnode<XMeasure, XNode>();
    XPython::bind.export_xnode<XPrimaryDriver, XDriver>();
    XPython::bind.export_xnode<XPrimaryDriverWithThread, XPrimaryDriver>();


    py::class_<XPrimaryDriver::RawData, shared_ptr<XPrimaryDriver::RawData>>(m, "RawData")
        .def(py::init())
        .def("push_int16", [](shared_ptr<XPrimaryDriver::RawData> &self, int16_t x){self->push(x);})
        .def("push_uint16", [](shared_ptr<XPrimaryDriver::RawData> &self, uint16_t x){self->push(x);})
        .def("push_int32", [](shared_ptr<XPrimaryDriver::RawData> &self, int32_t x){self->push(x);})
        .def("push_uint32", [](shared_ptr<XPrimaryDriver::RawData> &self, uint32_t x){self->push(x);})
        .def("push_int64", [](shared_ptr<XPrimaryDriver::RawData> &self, int64_t x){self->push(x);})
        .def("push_uint64", [](shared_ptr<XPrimaryDriver::RawData> &self, uint64_t x){self->push(x);})
        .def("push_double", [](shared_ptr<XPrimaryDriver::RawData> &self, double x){self->push(x);});
    py::class_<XPrimaryDriver::RawDataReader>(m, "RawDataReader")
        .def("pop_int16", [](XPrimaryDriver::RawDataReader &self){return self.pop<int16_t>();})
        .def("pop_uint16", [](XPrimaryDriver::RawDataReader &self){return self.pop<uint16_t>();})
        .def("pop_int32", [](XPrimaryDriver::RawDataReader &self){return self.pop<int32_t>();})
        .def("pop_uint32", [](XPrimaryDriver::RawDataReader &self){return self.pop<uint32_t>();})
        .def("pop_int64", [](XPrimaryDriver::RawDataReader &self){return self.pop<int64_t>();})
        .def("pop_uint64", [](XPrimaryDriver::RawDataReader &self){return self.pop<uint64_t>();})
        .def("pop_double", [](XPrimaryDriver::RawDataReader &self){return self.pop<double>();});


    XPython::bind.export_xnode<XSecondaryDriver, XDriver>("XSecondaryDriver");
//    XPython::bind.export_xnode<XPythonDriver<XSecondaryDriver>, XSecondaryDriver>();
    {   auto [node, payload] = XPython::bind.export_xpythondriver
        <XPythonSecondaryDriver, XSecondaryDriver, XPythonSecondaryDriverHelper>("XPythonSecondaryDriver");
        (*node)
            .def("visualize", &XPythonSecondaryDriver::visualize)
//            .def("analyze", &XPythonSecondaryDriver::analyze)
            .def("checkDependency", &XPythonSecondaryDriver::checkDependency)
            .def("requestAnalysis", [](shared_ptr<XPythonSecondaryDriver> &self){
                self->requestAnalysis();})
            .def("connect", [](shared_ptr<XPythonSecondaryDriver> &self,
                 const shared_ptr<XPointerItemNode<XDriverList> > &selecter){self->connect(selecter);});
        (*payload);
    }

    //Exceptions
    py::register_exception<XDriver::XRecordError>(m, "KAMERecordError", PyExc_ValueError);
    py::register_exception<XDriver::XSkippedRecordError>(m, "KAMESkippedRecordError", PyExc_InterruptedError);
    py::register_exception<XDriver::XBufferUnderflowRecordError>(m, "KAMEBufferUnderflowRecordError", PyExc_ValueError);
}
void
KAMEPyBind::export_embedded_module_interface(pybind11::module_& m) {
    {   auto [node, payload] = XPython::bind.export_xnode<XInterface, XNode>();
        (*node)
            .def("__enter__", [](shared_ptr<XInterface> &self){
                py::gil_scoped_release unguard;
                self->lock();})
            .def("__exit__", [](shared_ptr<XInterface> &self, pybind11::args){
                self->unlock();})
            .def("isOpened", &XInterface::isOpened);
    }

    py::register_exception<XInterface::XInterfaceError>(m, "KAMEInterfaceError", PyExc_IOError);
    py::register_exception<XInterface::XConvError>(m, "KAMEInterfaceConvError", PyExc_IOError);
    py::register_exception<XInterface::XCommError>(m, "KAMEInterfaceCommError", PyExc_IOError);
    py::register_exception<XInterface::XOpenInterfaceError>(m, "KAMEInterfaceOpenError", PyExc_IOError);
    py::register_exception<XInterface::XUnsupportedFeatureError>(m, "KAMEInterfaceUnsupportedFeatureError", PyExc_IOError);
}
void
KAMEPyBind::export_embedded_module_xqcon(pybind11::module_& m) {
    //QWidget
    py::class_<QWidget>(m, "QWidget")
        .def("objectName", [](const QWidget *self)->std::string{return self->objectName().toStdString();})
        .def("children", [](const QWidget *self)->std::vector<QWidget*>{
            if( !isMainThread())
                throw std::runtime_error("Be called from main thread.");
            std::vector<QWidget*> list;
            for(auto &&x: self->children())
                if(auto y = dynamic_cast<QWidget*>(x))
                    list.push_back(y);
            return list;
        })
        .def("findChildWidget", [](const QWidget *self, const std::string &name)->QWidget*{
            if( !isMainThread())
                throw std::runtime_error("Be called from main thread.");
            return self->findChild<QWidget*>(name.c_str());
        }, py::return_value_policy::reference);


    //XQ**Connector
    py::class_<XQConnectorHolder_, qshared_ptr<XQConnectorHolder_>>(m, "XQConnector")
        .def_static("connectedNode", [](const QWidget *item)->shared_ptr<XNode>{
            return XQConnector::connectedNode(item);
        })
        .def("__repr__", [](qshared_ptr<XQConnectorHolder_> &self)->std::string{
            return formatString("<xqconnector[%s] @%p>", typeid(self).name(), &*self);
        })
        .def("isAlive", [](qshared_ptr<XQConnectorHolder_> &self)->bool{
            return self->isAlive();
        });
    export_xqcon<XQButtonConnector, XTouchableNode, QAbstractButton>();
    export_xqcon<XQLineEditConnector, XValueNodeBase, QLineEdit>();
    export_xqcon<XQTextEditConnector, XValueNodeBase, QTextEdit>();
    export_xqcon<XQSpinBoxConnector, XIntNode, QSpinBox>();
    export_xqcon<XQSpinBoxUnsignedConnector, XUIntNode, QSpinBox>();
    export_xqcon<XQDoubleSpinBoxConnector, XDoubleNode, QDoubleSpinBox>();
    export_xqcon<XQLabelConnector, XValueNodeBase, QLabel>();
    export_xqcon<XQLCDNumberConnector, XDoubleNode, QLCDNumber>();
    export_xqcon<XQLedConnector, XBoolNode, QPushButton>();
    export_xqcon<XQToggleButtonConnector, XBoolNode, QAbstractButton>();
    export_xqcon<XQListWidgetConnector, XItemNodeBase, QListWidget, const Snapshot &>();
    export_xqcon<XQComboBoxConnector, XItemNodeBase, QComboBox, const Snapshot &>();
    export_xqcon<XColorConnector, XHexNode, QPushButton>();

}

